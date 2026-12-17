#!/usr/bin/env python3
"""Run alternating local Ollama inference benchmarks without touching the installed service."""

from __future__ import annotations

import ast
import hashlib
import html
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BENCH_ROOT = ROOT / "build" / "bench"
BASELINE_BIN = BENCH_ROOT / "upstream-baseline" / "ollama"
FORK_BIN = BENCH_ROOT / "fork-vulkan" / "ollama"
MODEL_STORE = Path(os.environ.get("OLLAMA_BENCH_MODEL_STORE", "/mnt/team512/.ollama/models"))
PROMPTS_PATH = ROOT / "benchmarks" / "prompts.json"
REQUESTED_MODELS = [
    name.strip()
    for name in os.environ.get(
        "OLLAMA_BENCH_MODELS",
        "qwen3:1.7b,qwen3.5:4b-mtp-q4_K_M,qwen3:30b",
    ).split(",")
    if name.strip()
]
REPEATS = max(1, int(os.environ.get("OLLAMA_BENCH_REPEATS", "3")))
CONTEXT_LENGTH = max(4096, int(os.environ.get("OLLAMA_BENCH_CONTEXT", "8192")))
MAX_LOG_BYTES = 8 * 1024 * 1024


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def request_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 30) -> Any:
    data = None if payload is None else json.dumps(payload).encode()
    headers = {} if data is None else {"Content-Type": "application/json"}
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def choose_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def process_env(port: int, home: Path, overrides: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    controlled = (
        "OLLAMA_HOST",
        "OLLAMA_MODELS",
        "OLLAMA_NOPRUNE",
        "OLLAMA_NO_CLOUD",
        "OLLAMA_NOHISTORY",
        "OLLAMA_KV_CACHE_TYPE",
        "OLLAMA_FLASH_ATTENTION",
        "OLLAMA_LLM_LIBRARY",
        "OLLAMA_VULKAN",
        "GGML_VK_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "ROCM_VISIBLE_DEVICES",
        "LLAMA_ARG_DEVICE",
        "LLAMA_ARG_TENSOR_SPLIT",
        "LLAMA_ARG_N_GPU_LAYERS",
        "LLAMA_ARG_CPU_MOE",
        "LLAMA_ARG_N_CPU_MOE",
        "LLAMA_ARG_FIT_TARGET",
    )
    for key in controlled:
        env.pop(key, None)
    env.update(
        {
            "HOME": str(home),
            "OLLAMA_HOST": f"127.0.0.1:{port}",
            "OLLAMA_MODELS": str(MODEL_STORE),
            "OLLAMA_NOPRUNE": "1",
            "OLLAMA_NO_CLOUD": "1",
            "OLLAMA_NOHISTORY": "1",
        }
    )
    if overrides:
        env.update(overrides)
    return env


class OllamaProcess:
    def __init__(self, binary: Path, overrides: dict[str, str] | None = None):
        if not binary.is_file():
            raise RuntimeError(f"required benchmark binary is missing: {binary}")
        self.binary = binary
        self.port = choose_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.home_obj = tempfile.TemporaryDirectory(prefix="ollama-bench-home-")
        self.home = Path(self.home_obj.name)
        self.log = tempfile.TemporaryFile(mode="w+b")
        try:
            self.process = subprocess.Popen(
                [str(binary), "serve"],
                cwd=ROOT,
                env=process_env(self.port, self.home, overrides),
                stdout=self.log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.final_log_text = ""
            try:
                self.wait_ready()
            except Exception:
                self.close()
                raise
        except Exception:
            if not self.log.closed:
                self.log.close()
            self.home_obj.cleanup()
            raise

    def wait_ready(self) -> None:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"benchmark server exited with status {self.process.returncode}: {self.log_text()[-3000:]}")
            try:
                request_json(f"{self.base_url}/api/version", timeout=2)
                return
            except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                time.sleep(0.25)
        raise TimeoutError(f"benchmark server did not start: {self.log_text()[-3000:]}")

    def log_text(self) -> str:
        self.log.flush()
        self.log.seek(0, os.SEEK_END)
        end = self.log.tell()
        self.log.seek(max(0, end - MAX_LOG_BYTES))
        return self.log.read().decode(errors="replace")

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait(timeout=5)
        self.final_log_text = self.log_text()
        self.log.close()
        self.home_obj.cleanup()

    def __enter__(self) -> "OllamaProcess":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def get_tags(server: OllamaProcess) -> set[str]:
    data = request_json(f"{server.base_url}/api/tags")
    return {str(item.get("name", "")) for item in data.get("models", [])}


def pull_models() -> int:
    print(f"Model store: {MODEL_STORE}")
    print("This target uses a private benchmark server and preserves existing models.")
    missing: list[str]
    with OllamaProcess(BASELINE_BIN) as server:
        available = get_tags(server)
        missing = [name for name in REQUESTED_MODELS if name not in available]
        if not missing:
            print("All requested model tags are already present.")
            return 0
        for model in missing:
            print(f"Pulling {model} ...", flush=True)
            result = request_json(
                f"{server.base_url}/api/pull",
                {"name": model, "stream": False},
                timeout=7200,
            )
            print(f"{model}: {result.get('status', 'completed')}", flush=True)
    return 0


def load_prompts() -> list[dict[str, Any]]:
    with PROMPTS_PATH.open(encoding="utf-8") as source:
        prompts = json.load(source)
    names = [item.get("name") for item in prompts]
    if names != ["coding", "json", "prose", "long_context"]:
        raise ValueError(f"unexpected benchmark prompt order or names: {names}")
    return prompts


def long_context_prompt(spec: dict[str, Any]) -> str:
    records = []
    for i in range(int(spec["long_context_repetitions"])):
        marker = "MARKER-ALPINE-731" if i == 91 else f"RECORD-{i:03d}"
        records.append(
            f"Record {i:03d}: The northern test station logged stable power, clear network routes, "
            f"and a maintenance window at 14:30. Its audit identifier is {marker}. "
            "The operator checked the checksum, documented the result, and stored the signed report."
        )
    return (
        spec["prompt"]
        + "\n".join(records)
        + "\nQuestion: What is the audit identifier in record 091? Reply with only the identifier."
    )


def prompt_text(spec: dict[str, Any]) -> str:
    if spec["name"] == "long_context":
        return long_context_prompt(spec)
    return str(spec["prompt"])


def correctness(spec: dict[str, Any], answer: str) -> tuple[bool, str]:
    check = spec["check"]
    if check == "json_schema":
        try:
            data = json.loads(answer)
        except json.JSONDecodeError:
            return False, "invalid-json"
        ok = (
            isinstance(data, dict)
            and set(data) == {"ok", "count", "items"}
            and data.get("ok") is True
            and data.get("count") == 3
            and data.get("items") == ["cedar", "maple", "birch"]
        )
        return ok, "json-schema"
    if check == "python_ast":
        code = re.sub(r"^```(?:python)?\s*|\s*```$", "", answer.strip(), flags=re.IGNORECASE)
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False, "python-syntax"
        functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        good = any(node.name == "normalize_scores" and [arg.arg for arg in node.args.args] == ["values"] for node in functions)
        return good, "python-ast-function-signature"
    if check == "long_context_marker":
        return "MARKER-ALPINE-731" in answer, "retrieval-marker"
    if check == "prose":
        return len(answer.split()) >= 25, "minimum-25-words"
    return bool(answer.strip()), "nonempty"


def generate_payload(model: str, prompt: str, options: dict[str, Any], format_value: str | None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "think": False,
        "stream": True,
        "keep_alive": "5m",
        "options": options,
    }
    if format_value:
        payload["format"] = format_value
    return payload


def get_model_info(server: OllamaProcess, model: str) -> dict[str, Any]:
    return request_json(f"{server.base_url}/api/show", {"model": model}, timeout=60)


def model_traits(info: dict[str, Any]) -> dict[str, Any]:
    data = info.get("model_info") or {}
    architecture = str(data.get("general.architecture", "unknown"))
    experts = 0
    for key, value in data.items():
        if key.endswith(".expert_count"):
            try:
                experts = max(experts, int(value))
            except (TypeError, ValueError):
                pass
    try:
        layers = int(data.get(f"{architecture}.block_count", 0))
    except (TypeError, ValueError):
        layers = 0
    try:
        mtp_layers = int(data.get(f"{architecture}.nextn_predict_layers", 0))
    except (TypeError, ValueError):
        mtp_layers = 0
    return {
        "architecture": architecture,
        "layers": layers,
        "expert_count": experts,
        "is_moe": experts > 0 or "moe" in architecture.lower(),
        "has_mtp": mtp_layers > 0 or "mtp" in str(info.get("details", {}).get("parent_model", "")).lower(),
        "mtp_layers": mtp_layers,
    }


def build_variants(traits: dict[str, Any]) -> list[dict[str, Any]]:
    variants = [
        {"name": "upstream-default", "source": "baseline", "env": {}, "options": {}},
        {"name": "fork-automatic", "source": "fork", "env": {}, "options": {}},
        {"name": "flash-forced-on", "source": "fork", "env": {"OLLAMA_FLASH_ATTENTION": "1"}, "options": {}},
        {"name": "flash-off", "source": "fork", "env": {"OLLAMA_FLASH_ATTENTION": "0"}, "options": {}},
        {"name": "kv-q8_0", "source": "fork", "env": {"OLLAMA_KV_CACHE_TYPE": "q8_0"}, "options": {}},
        {"name": "fit-target-512", "source": "fork", "env": {"LLAMA_ARG_FIT_TARGET": "512"}, "options": {}},
    ]
    if traits["is_moe"]:
        variants.extend(
            [
                {"name": "cpu-moe-all", "source": "fork", "env": {"LLAMA_ARG_CPU_MOE": "1"}, "options": {}},
                {
                    "name": "cpu-moe-first-half",
                    "source": "fork",
                    "env": {"LLAMA_ARG_N_CPU_MOE": str(max(1, traits["layers"] // 2))},
                    "options": {},
                },
            ]
        )
    variants.append(
        {
            "name": "combined",
            "source": "fork",
            "env": {
                "OLLAMA_KV_CACHE_TYPE": "q8_0",
                "LLAMA_ARG_FIT_TARGET": "512",
                **({"LLAMA_ARG_CPU_MOE": "1"} if traits["is_moe"] else {}),
            },
            "options": {},
        }
    )
    if traits["has_mtp"]:
        variants.extend(
            [
                {"name": "upstream-mtp-4", "source": "baseline", "env": {}, "options": {"draft_num_predict": 4}},
                {"name": "fork-mtp-1", "source": "fork", "env": {}, "options": {"draft_num_predict": 1}},
                {"name": "fork-mtp-2", "source": "fork", "env": {}, "options": {"draft_num_predict": 2}},
                {"name": "fork-mtp-8", "source": "fork", "env": {}, "options": {"draft_num_predict": 8}},
                {"name": "fork-mtp-off", "source": "fork", "env": {}, "options": {"draft_num_predict": 0}},
            ]
        )
    return variants


def read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip(), 0)
    except (OSError, ValueError):
        return None


def gpu_readings() -> tuple[int | None, int | None, int | None]:
    for busy in Path("/sys/class/drm").glob("card[0-9]/device/gpu_busy_percent"):
        vendor = read_int(busy.parent / "vendor")
        if vendor not in (0x1002, 0x10005):
            continue
        return (
            read_int(busy),
            read_int(busy.parent / "mem_info_vram_used"),
            read_int(busy.parent / "mem_info_vram_total"),
        )
    return None, None, None


def process_tree(pid: int) -> set[int]:
    found = {pid}
    pending = [pid]
    while pending:
        current = pending.pop()
        children_path = Path(f"/proc/{current}/task/{current}/children")
        try:
            children = [int(value) for value in children_path.read_text().split()]
        except (OSError, ValueError):
            continue
        for child in children:
            if child not in found:
                found.add(child)
                pending.append(child)
    return found


def pss_bytes(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def parse_proc_memory(meminfo: str, vmstat: str) -> dict[str, int | None]:
    parsed: dict[str, int | None] = {
        "mem_available_bytes": None,
        "swap_free_bytes": None,
        "swap_in_pages": None,
        "swap_out_pages": None,
    }
    for line in meminfo.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        if key not in {"MemAvailable", "SwapFree"}:
            continue
        try:
            amount_kib = int(value.split()[0])
        except (ValueError, IndexError):
            continue
        parsed["mem_available_bytes" if key == "MemAvailable" else "swap_free_bytes"] = amount_kib * 1024
    for line in vmstat.splitlines():
        fields = line.split()
        if len(fields) != 2 or fields[0] not in {"pswpin", "pswpout"}:
            continue
        try:
            amount = int(fields[1])
        except ValueError:
            continue
        parsed["swap_in_pages" if fields[0] == "pswpin" else "swap_out_pages"] = amount
    return parsed


def system_memory_readings() -> dict[str, int | None]:
    try:
        meminfo = Path("/proc/meminfo").read_text()
        vmstat = Path("/proc/vmstat").read_text()
    except OSError:
        return parse_proc_memory("", "")
    return parse_proc_memory(meminfo, vmstat)


class ResourceSampler:
    def __init__(self, pid: int):
        self.pid = pid
        self.stop_event = threading.Event()
        self.samples: list[dict[str, int | None]] = []
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self) -> None:
        while not self.stop_event.is_set():
            busy, used, total = gpu_readings()
            ram = sum(pss_bytes(pid) for pid in process_tree(self.pid))
            self.samples.append(
                {
                    "gpu_busy_percent": busy,
                    "vram_used_bytes": used,
                    "vram_total_bytes": total,
                    "runner_ram_pss_bytes": ram,
                    **system_memory_readings(),
                }
            )
            self.stop_event.wait(0.2)

    def start(self) -> None:
        self.thread.start()

    def close(self) -> dict[str, Any]:
        self.stop_event.set()
        self.thread.join(timeout=2)
        values = lambda key: [int(s[key]) for s in self.samples if isinstance(s.get(key), int)]
        busy = values("gpu_busy_percent")
        vram = values("vram_used_bytes")
        totals = values("vram_total_bytes")
        ram = [value for value in values("runner_ram_pss_bytes") if value > 0]
        mem_available = values("mem_available_bytes")
        swap_free = values("swap_free_bytes")
        swap_in_pages = values("swap_in_pages")
        swap_out_pages = values("swap_out_pages")
        baseline_busy = statistics.median(busy[:3]) if busy else None
        active_busy = busy[3:] if len(busy) > 3 else busy
        page_size = os.sysconf("SC_PAGE_SIZE")
        swap_in_delta = max(0, swap_in_pages[-1] - swap_in_pages[0]) if len(swap_in_pages) > 1 else 0
        swap_out_delta = max(0, swap_out_pages[-1] - swap_out_pages[0]) if len(swap_out_pages) > 1 else 0
        return {
            "gpu_busy_avg_percent": round(statistics.mean(active_busy), 2) if active_busy else None,
            "gpu_busy_peak_percent": max(busy) if busy else None,
            "gpu_busy_baseline_percent": baseline_busy,
            "gpu_busy_delta_peak_percent": max(0, max(active_busy) - baseline_busy) if active_busy and baseline_busy is not None else None,
            "vram_start_bytes": vram[0] if vram else None,
            "vram_peak_bytes": max(vram) if vram else None,
            "vram_delta_bytes": max(vram) - vram[0] if vram else None,
            "vram_total_bytes": max(totals) if totals else None,
            "runner_ram_pss_peak_bytes": max(ram) if ram else None,
            "system_mem_available_min_bytes": min(mem_available) if mem_available else None,
            "swap_free_start_bytes": swap_free[0] if swap_free else None,
            "swap_free_min_bytes": min(swap_free) if swap_free else None,
            "swap_in_pages_delta": swap_in_delta if swap_in_pages else None,
            "swap_out_pages_delta": swap_out_delta if swap_out_pages else None,
            "swap_io_delta_bytes": (swap_in_delta + swap_out_delta) * page_size if swap_in_pages and swap_out_pages else None,
            "resource_sample_count": len(self.samples),
        }


def parse_offloaded_layers(log: str) -> tuple[int | None, int | None]:
    matches = re.findall(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers?\s+to\s+GPU", log, re.IGNORECASE)
    if not matches:
        return None, None
    loaded, total = matches[-1]
    return int(loaded), int(total)


def gpu_verification(log: str, resources: dict[str, Any]) -> tuple[str, int | None, int | None]:
    loaded, total = parse_offloaded_layers(log)
    mentions_vulkan = bool(re.search(r"Vulkan\d|RADV|libggml-vulkan", log, re.IGNORECASE))
    busy = resources.get("gpu_busy_peak_percent")
    delta = resources.get("gpu_busy_delta_peak_percent")
    if loaded and loaded > 0 and mentions_vulkan and isinstance(delta, (int, float)) and delta > 0:
        status = "Vulkan offload and GPU busy counter observed"
    elif loaded and loaded > 0:
        status = "GPU layers reported; utilization counter or Vulkan log evidence incomplete"
    elif total is not None or (isinstance(busy, int) and busy == 0):
        status = "CPU fallback suspected; investigate runner log and device sensor"
    else:
        status = "GPU use unconfirmed; device sensor unavailable"
    return status, loaded, total


def run_request(
    server: OllamaProcess,
    model: str,
    spec: dict[str, Any],
    variant: dict[str, Any],
    num_predict: int | None = None,
) -> tuple[dict[str, Any], str]:
    text = prompt_text(spec)
    options: dict[str, Any] = {
        "num_ctx": CONTEXT_LENGTH,
        "num_predict": int(spec["num_predict"] if num_predict is None else num_predict),
        "temperature": 0,
        "seed": 42,
        "top_k": 40,
        "top_p": 0.9,
    }
    options.update(variant["options"])
    payload = generate_payload(model, text, options, spec.get("format"))
    encoded = json.dumps(payload).encode()
    request = urllib.request.Request(
        f"{server.base_url}/api/generate",
        data=encoded,
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    first_token: float | None = None
    pieces: list[str] = []
    final: dict[str, Any] = {}
    with urllib.request.urlopen(request, timeout=7200) as response:
        for raw_line in response:
            if not raw_line.strip():
                continue
            item = json.loads(raw_line)
            piece = str(item.get("response", ""))
            if piece and first_token is None:
                first_token = time.monotonic() - started
            pieces.append(piece)
            if item.get("done"):
                final = item
    answer = "".join(pieces)
    wall_seconds = time.monotonic() - started
    if not final:
        raise RuntimeError("generate stream ended without final timing metadata")
    if not answer.strip():
        raise RuntimeError("model returned an empty response; benchmark output is not valid")
    ok, check = correctness(spec, answer)
    prompt_count = int(final.get("prompt_eval_count", 0) or 0)
    prompt_duration = int(final.get("prompt_eval_duration", 0) or 0)
    eval_count = int(final.get("eval_count", 0) or 0)
    eval_duration = int(final.get("eval_duration", 0) or 0)
    result = {
        "workload": spec["name"],
        "correct": ok,
        "correctness_check": check,
        "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
        "answer_chars": len(answer),
        "prompt_eval_count": prompt_count,
        "prompt_eval_duration_seconds": prompt_duration / 1e9 if prompt_duration else None,
        "prefill_tokens_per_second": prompt_count / (prompt_duration / 1e9) if prompt_count and prompt_duration else None,
        "eval_count": eval_count,
        "eval_duration_seconds": eval_duration / 1e9 if eval_duration else None,
        "generation_tokens_per_second": eval_count / (eval_duration / 1e9) if eval_count and eval_duration else None,
        "first_token_seconds": first_token,
        "total_duration_seconds": int(final.get("total_duration", 0) or 0) / 1e9 or None,
        "load_duration_seconds": int(final.get("load_duration", 0) or 0) / 1e9,
        "wall_duration_seconds": wall_seconds,
    }
    return result, answer


def estimate_cache_hit_rate(initial_prompt_count: int, repeated_prompt_count: int) -> float | None:
    if initial_prompt_count <= 0:
        return None
    return round(max(0.0, min(1.0, (initial_prompt_count - repeated_prompt_count) / initial_prompt_count)), 4)


def cache_reuse_measure(
    server: OllamaProcess,
    model: str,
    spec: dict[str, Any],
    variant: dict[str, Any],
    initial_prompt_count: int,
) -> float | None:
    if initial_prompt_count <= 0:
        return None
    repeated, _ = run_request(server, model, spec, variant, num_predict=4)
    return estimate_cache_hit_rate(initial_prompt_count, repeated["prompt_eval_count"])


def benchmark_variant(
    server: OllamaProcess,
    model: str,
    variant: dict[str, Any],
    repeat: int,
    trial_id: str,
    prompts: list[dict[str, Any]],
    results: Any,
) -> dict[str, Any]:
    sampler = ResourceSampler(server.process.pid)
    sampler.start()
    time.sleep(0.5)
    failure: str | None = None
    cache_rate: float | None = None
    initial_long_context_prompt_count = 0
    try:
        workload_order = rotate(prompts, repeat % len(prompts))
        for item_index, spec in enumerate(workload_order):
            metrics, _ = run_request(server, model, spec, variant)
            if spec["name"] == "long_context":
                initial_long_context_prompt_count = metrics["prompt_eval_count"]
            record = {
                "record_type": "measurement",
                "timestamp": now(),
                "trial_id": trial_id,
                "repeat": repeat + 1,
                "variant": variant["name"],
                "source": variant["source"],
                "environment": variant["env"],
                "model": model,
                "phase": "cold_model_load" if item_index == 0 else "warm",
                **metrics,
            }
            results.write(json.dumps(record, sort_keys=True) + "\n")
            results.flush()
        cache_rate = cache_reuse_measure(
            server,
            model,
            next(p for p in prompts if p["name"] == "long_context"),
            variant,
            initial_long_context_prompt_count,
        )
    except Exception as error:
        failure = f"{type(error).__name__}: {str(error)[:500]}"
        print(f"FAILED {trial_id}: {failure}", flush=True)
    resources = sampler.close()
    logs = server.log_text()
    gpu_status, offloaded, total_layers = gpu_verification(logs, resources)
    return {
        "record_type": "session",
        "timestamp": now(),
        "trial_id": trial_id,
        "variant": variant["name"],
        "source": variant["source"],
        "environment": variant["env"],
        "model": model,
        "cache_hit_rate_estimate": cache_rate,
        "gpu_verification": gpu_status,
        "offloaded_layers": offloaded,
        "total_layers": total_layers,
        "vulkan_log_seen": bool(re.search(r"Vulkan\d|RADV|libggml-vulkan", logs, re.IGNORECASE)),
        "failure": failure,
        **resources,
    }


def rotate(values: list[Any], offset: int) -> list[Any]:
    if not values:
        return values
    offset %= len(values)
    return values[offset:] + values[:offset]


def run_benchmarks() -> int:
    prompts = load_prompts()
    for binary in (BASELINE_BIN, FORK_BIN):
        if not binary.is_file():
            raise RuntimeError(f"missing binary {binary}; build both Vulkan targets first")
    if not MODEL_STORE.is_dir():
        raise RuntimeError(f"model store does not exist: {MODEL_STORE}; run make -s bench-prepare-models")

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
    results_dir = ROOT / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / f"rx6600xt-{stamp}.jsonl"
    report_path = results_path.with_suffix(".md")
    chart_path = results_path.with_suffix(".svg")
    metadata = {
        "record_type": "metadata",
        "started_at": now(),
        "baseline_commit": "1abe35e6e6e777e858bbfbba283667ee8d516801",
        "fork_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "llama_cpp_version": (ROOT / "LLAMA_CPP_VERSION").read_text().strip(),
        "backend": "Vulkan/RADV, unless logs show otherwise",
        "models": REQUESTED_MODELS,
        "repeats": REPEATS,
        "context_length": CONTEXT_LENGTH,
        "model_store": str(MODEL_STORE),
        "cold_definition": "first request after a fresh local Ollama process; OS page cache is not flushed",
        "cache_definition": "estimated saved prompt tokens from repeated identical prompt_eval_count",
    }
    with results_path.open("x", encoding="utf-8") as results:
        results.write(json.dumps(metadata, sort_keys=True) + "\n")
        for model in REQUESTED_MODELS:
            print(f"Inspecting {model} ...", flush=True)
            with OllamaProcess(BASELINE_BIN) as probe:
                if model not in get_tags(probe):
                    print(f"SKIP {model}: not installed; run make -s bench-prepare-models", flush=True)
                    results.write(json.dumps({"record_type": "unavailable", "model": model}) + "\n")
                    continue
                info = get_model_info(probe, model)
            traits = model_traits(info)
            variants = build_variants(traits)
            print(
                f"{model}: architecture={traits['architecture']} layers={traits['layers']} "
                f"experts={traits['expert_count']} mtp={traits['has_mtp']} variants={len(variants)}",
                flush=True,
            )
            results.write(json.dumps({"record_type": "model", "model": model, **traits}, sort_keys=True) + "\n")
            for repeat in range(REPEATS):
                order = rotate(variants, repeat)
                if repeat % 2:
                    order.reverse()
                for variant in order:
                    binary = BASELINE_BIN if variant["source"] == "baseline" else FORK_BIN
                    trial_id = f"{model}-r{repeat + 1}-{variant['name']}"
                    print(f"[{repeat + 1}/{REPEATS}] {trial_id}", flush=True)
                    try:
                        with OllamaProcess(binary, variant["env"]) as server:
                            record = benchmark_variant(server, model, variant, repeat, trial_id, prompts, results)
                        results.write(json.dumps(record, sort_keys=True) + "\n")
                        results.flush()
                    except Exception as error:
                        record = {
                            "record_type": "session",
                            "timestamp": now(),
                            "trial_id": trial_id,
                            "variant": variant["name"],
                            "source": variant["source"],
                            "environment": variant["env"],
                            "model": model,
                            "failure": f"{type(error).__name__}: {str(error)[:500]}",
                            "gpu_verification": "process failed before inference",
                        }
                        print(f"FAILED {trial_id}: {record['failure']}", flush=True)
                        results.write(json.dumps(record, sort_keys=True) + "\n")
                        results.flush()
    generate_report(results_path, report_path, chart_path)
    print(f"Results: {results_path}")
    print(f"Report:  {report_path}")
    print(f"Chart:   {chart_path}")
    return 0


def median(values: list[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def generate_report(results_path: Path, report_path: Path, chart_path: Path) -> None:
    records = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line]
    metadata = next((item for item in records if item.get("record_type") == "metadata"), {})
    measurements = [item for item in records if item.get("record_type") == "measurement"]
    sessions = [item for item in records if item.get("record_type") == "session"]
    unavailable = [item["model"] for item in records if item.get("record_type") == "unavailable"]
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in measurements:
        grouped[(item["model"], item["variant"], item["workload"])].append(item)
    session_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in sessions:
        session_group[(item["model"], item["variant"])].append(item)

    lines = [
        "# RX 6600 XT Ollama Vulkan Benchmark",
        "",
        f"Generated: {now()}",
        f"Baseline commit: `{metadata.get('baseline_commit', 'unknown')}`",
        f"Fork commit: `{metadata.get('fork_commit', 'unknown')}`",
        f"Pinned llama.cpp: `{metadata.get('llama_cpp_version', 'unknown')}`",
        f"Repeats: {metadata.get('repeats', 'unknown')}; context: {metadata.get('context_length', 'unknown')} tokens.",
        "",
        "The first request in each fresh benchmark process is labeled `cold_model_load`; later prompts are warm. The OS page cache is not flushed. Generation speedup is `(variant / upstream - 1) × 100`; latency speedup is `(upstream / variant - 1) × 100`. Cache hit rate estimates saved input tokens by comparing the initial long-context request with one identical repeat.",
        "",
        "The coding check parses Python syntax and the required function signature without executing generated code. The JSON check validates exact keys and values, the long-context check searches for the requested marker, and prose checks a minimum length. These checks detect common output failures but are not a general quality evaluation.",
        "",
    ]
    if unavailable:
        lines.extend(["Unavailable requested tags: " + ", ".join(f"`{m}`" for m in unavailable) + ".", ""])
    models = sorted({key[0] for key in grouped})
    for model in models:
        lines.extend([f"## {model}", "", "| Variant | Workload | Gen tok/s | Δ gen | Prefill tok/s | TTFT s | Total s | Correct |", "|---|---|---:|---:|---:|---:|---:|---:|"])
        baseline_by_workload: dict[str, float] = {}
        for (candidate, variant, workload), items in grouped.items():
            if candidate != model or variant != "upstream-default":
                continue
            value = median([float(item["generation_tokens_per_second"]) for item in items if item.get("generation_tokens_per_second") is not None])
            if value is not None:
                baseline_by_workload[workload] = value
        for (candidate, variant, workload), items in sorted(grouped.items()):
            if candidate != model:
                continue
            gen = median([float(item["generation_tokens_per_second"]) for item in items if item.get("generation_tokens_per_second") is not None])
            prefill = median([float(item["prefill_tokens_per_second"]) for item in items if item.get("prefill_tokens_per_second") is not None])
            ttft = median([float(item["first_token_seconds"]) for item in items if item.get("first_token_seconds") is not None])
            total = median([float(item["total_duration_seconds"]) for item in items if item.get("total_duration_seconds") is not None])
            ref = baseline_by_workload.get(workload)
            delta = f"{(gen / ref - 1) * 100:+.1f}%" if gen is not None and ref else "—"
            correct = "yes" if items and all(item.get("correct") for item in items) else "no"
            values = [gen, prefill, ttft, total]
            formatted = [f"{value:.2f}" if value is not None else "—" for value in values]
            lines.append(f"| {variant} | {workload} | {formatted[0]} | {delta} | {formatted[1]} | {formatted[2]} | {formatted[3]} | {correct} |")
        lines.extend(["", "| Variant | Outcome | VRAM peak MiB | VRAM delta MiB | RAM PSS peak MiB | MemAvailable min MiB | Swap I/O MiB | Cache hit estimate | GPU/backend verification |", "|---|---|---:|---:|---:|---:|---:|---:|---|"])
        for (candidate, variant), items in sorted(session_group.items()):
            if candidate != model:
                continue
            vram = median([float(item["vram_peak_bytes"]) / (1024 * 1024) for item in items if item.get("vram_peak_bytes") is not None])
            vram_delta = median([float(item["vram_delta_bytes"]) / (1024 * 1024) for item in items if item.get("vram_delta_bytes") is not None])
            ram = median([float(item["runner_ram_pss_peak_bytes"]) / (1024 * 1024) for item in items if item.get("runner_ram_pss_peak_bytes") is not None])
            mem_available = median([float(item["system_mem_available_min_bytes"]) / (1024 * 1024) for item in items if item.get("system_mem_available_min_bytes") is not None])
            swap_io = median([float(item["swap_io_delta_bytes"]) / (1024 * 1024) for item in items if item.get("swap_io_delta_bytes") is not None])
            cache = median([float(item["cache_hit_rate_estimate"]) * 100 for item in items if item.get("cache_hit_rate_estimate") is not None])
            states = sorted({item.get("gpu_verification", "unknown") for item in items})
            failures = [item.get("failure") for item in items if item.get("failure")]
            outcome = f"failed ({len(failures)})" if failures else "completed"
            lines.append(f"| {variant} | {outcome} | {vram if vram is not None else '—'} | {vram_delta if vram_delta is not None else '—'} | {ram if ram is not None else '—'} | {mem_available if mem_available is not None else '—'} | {swap_io if swap_io is not None else '—'} | {f'{cache:.1f}%' if cache is not None else '—'} | {'; '.join(states)} |")
        lines.append("")

    lines.extend(
        [
            "## Interpretation",
            "",
            "Promote a setting to an automatic default only when repeated runs show at least 5% improvement, no workload regresses by more than 3%, correctness checks pass, and no OOM, stability, or swapping issue appears. Settings below that bar remain opt-in or unchanged.",
            "",
            "ROCm was unavailable during the recorded hardware audit. The pinned llama.cpp has `--cpu-moe` and `--n-cpu-moe`; it does not have `--moe-cache-mib` or `--moe-cache-cpu-share`. This matrix tests CPU expert placement only for detected MoE models.",
            "",
            f"Raw results: `{results_path.relative_to(ROOT)}`. SVG chart: `{chart_path.relative_to(ROOT)}`.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    generate_chart(grouped, chart_path)


def generate_chart(grouped: dict[tuple[str, str, str], list[dict[str, Any]]], chart_path: Path) -> None:
    by_variant: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (model, variant, _workload), items in grouped.items():
        values = [float(item["generation_tokens_per_second"]) for item in items if item.get("generation_tokens_per_second") is not None]
        if values:
            by_variant[(model, variant)].extend(values)
    series = [(model, variant, statistics.median(values)) for (model, variant), values in by_variant.items()]
    if not series:
        chart_path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="640" height="80"><text x="12" y="32">No benchmark measurements recorded.</text></svg>\n', encoding="utf-8")
        return
    width, row_height = 1000, 24
    height = 70 + len(series) * row_height
    maximum = max(item[2] for item in series) or 1.0
    bars = []
    for index, (model, variant, value) in enumerate(sorted(series)):
        y = 45 + index * row_height
        label = html.escape(f"{model} / {variant}")
        bar_width = int(560 * value / maximum)
        bars.append(
            f'<text x="10" y="{y + 14}" font-size="12">{label}</text>'
            f'<rect x="420" y="{y}" width="{bar_width}" height="16" fill="#5378c4"/>'
            f'<text x="{430 + bar_width}" y="{y + 13}" font-size="12">{value:.2f} tok/s</text>'
        )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="white"/>'
        '<text x="10" y="24" font-size="16" font-weight="bold">Median generation throughput by model and configuration</text>'
        + "".join(bars)
        + "</svg>\n"
    )
    chart_path.write_text(svg, encoding="utf-8")


def validate() -> int:
    prompts = load_prompts()
    long_prompt = long_context_prompt(next(item for item in prompts if item["name"] == "long_context"))
    if "MARKER-ALPINE-731" not in long_prompt:
        raise ValueError("long-context prompt does not include its retrieval marker")
    if len(build_variants({"is_moe": True, "layers": 32, "has_mtp": True})) < 10:
        raise ValueError("expected isolated and combined variants for MoE/MTP models")
    for spec in prompts:
        if spec.get("num_predict", 0) <= 0:
            raise ValueError(f"invalid generation limit for {spec['name']}")
    json_spec = next(item for item in prompts if item["name"] == "json")
    if not correctness(json_spec, '{"ok":true,"count":3,"items":["cedar","maple","birch"]}')[0]:
        raise ValueError("JSON correctness check rejects its expected output")
    code_spec = next(item for item in prompts if item["name"] == "coding")
    if not correctness(code_spec, "def normalize_scores(values):\n    return values")[0]:
        raise ValueError("Python correctness check rejects its expected signature")
    if correctness(code_spec, "")[0]:
        raise ValueError("empty generated output must fail the correctness check")
    payload = generate_payload("model", "prompt", {"temperature": 0}, "json")
    if payload.get("think") is not False or payload.get("format") != "json":
        raise ValueError("benchmark requests must disable reasoning and preserve JSON mode")
    memory = parse_proc_memory("MemAvailable: 4096 kB\nSwapFree: 1024 kB\n", "pswpin 3\npswpout 5\n")
    if memory != {
        "mem_available_bytes": 4 * 1024 * 1024,
        "swap_free_bytes": 1024 * 1024,
        "swap_in_pages": 3,
        "swap_out_pages": 5,
    }:
        raise ValueError("memory and swap telemetry parser is inconsistent")
    if estimate_cache_hit_rate(1000, 250) != 0.75 or estimate_cache_hit_rate(0, 0) is not None:
        raise ValueError("cache hit estimate does not match saved prompt-token counts")
    if parse_offloaded_layers("llama_model_load: offloaded 24/33 layers to GPU") != (24, 33):
        raise ValueError("GPU offload log parser does not recognize llama.cpp output")
    print(f"validated {len(prompts)} workloads and benchmark matrix configuration")
    return 0


def report_latest() -> int:
    results = sorted((ROOT / "benchmarks" / "results").glob("rx6600xt-*.jsonl"))
    if not results:
        raise RuntimeError("no benchmark result files found")
    results_path = results[-1]
    generate_report(results_path, results_path.with_suffix(".md"), results_path.with_suffix(".svg"))
    print(f"Report: {results_path.with_suffix('.md')}")
    print(f"Chart:  {results_path.with_suffix('.svg')}")
    return 0


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in {"pull", "run", "validate", "report"}:
        print(f"usage: {sys.argv[0]} {{pull|run|validate|report}}", file=sys.stderr)
        return 2
    try:
        if sys.argv[1] == "pull":
            return pull_models()
        if sys.argv[1] == "run":
            return run_benchmarks()
        if sys.argv[1] == "report":
            return report_latest()
        return validate()
    except (OSError, RuntimeError, TimeoutError, urllib.error.URLError, json.JSONDecodeError) as error:
        print(f"benchmark error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
