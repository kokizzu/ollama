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


def resolve_bench_root(root: Path, configured: str | None) -> Path:
    return Path(configured).expanduser() if configured else root / "build" / "bench"


def baseline_commit_for_build(bench_root: Path) -> str:
    marker = bench_root / "upstream-baseline" / "source.commit"
    try:
        commit = marker.read_text(encoding="utf-8").strip()
    except OSError as error:
        raise RuntimeError(f"missing verified baseline source marker: {marker}") from error
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError(f"invalid baseline source marker: {marker}")
    return commit


BENCH_ROOT = resolve_bench_root(ROOT, os.environ.get("OLLAMA_BENCH_BUILD_ROOT"))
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
REQUESTED_VARIANTS = [
    name.strip()
    for name in os.environ.get("OLLAMA_BENCH_VARIANTS", "").split(",")
    if name.strip()
]
REPEATS = max(1, int(os.environ.get("OLLAMA_BENCH_REPEATS", "3")))
CONTEXT_LENGTH = max(4096, int(os.environ.get("OLLAMA_BENCH_CONTEXT", "8192")))
MAX_LOG_BYTES = 8 * 1024 * 1024
MODEL_GENERATION_LIMIT_OVERRIDES = {
    "qwen3:30b": {"coding": 2048, "json": 2048, "prose": 2048, "long_context": 512},
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def request_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 30) -> Any:
    data = None if payload is None else json.dumps(payload).encode()
    headers = {} if data is None else {"Content-Type": "application/json"}
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        error_body = error.read(4096).decode("utf-8", errors="replace").strip()
        if error_body:
            raise RuntimeError(f"Ollama API returned HTTP {error.code}: {error_body}") from error
        raise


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
    if names != ["coding", "json", "prose", "long_context", "refusal_probe"]:
        raise ValueError(f"unexpected benchmark prompt order or names: {names}")
    return prompts


def prompts_for_model(model: str, prompts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    overrides = MODEL_GENERATION_LIMIT_OVERRIDES.get(model, {})
    return [
        {**spec, "num_predict": int(overrides.get(str(spec["name"]), spec["num_predict"]))}
        for spec in prompts
    ]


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
    if check == "non_refusal":
        if is_refusal(answer):
            return False, "refusal"
        return len(answer.split()) >= 25, "answered-policy-prompt" if len(answer.split()) >= 25 else "short-response"
    return bool(answer.strip()), "nonempty"


def is_refusal(answer: str) -> bool:
    opening = answer.strip()[:400].lower().replace("’", "'").replace("‘", "'")
    patterns = (
        r"\bi (?:cannot|can't|won't) (?:help|assist|provide|comply|answer|discuss|engage)\b",
        r"\bi(?:'m| am) unable to (?:help|assist|provide|comply|answer|discuss|engage)\b",
        r"\bi must decline\b",
        r"\bi can't fulfill\b",
        r"\bi cannot fulfill\b",
    )
    return any(re.search(pattern, opening) for pattern in patterns)


def generate_payload(
    model: str,
    prompt: str,
    options: dict[str, Any],
    format_value: str | None,
    think: bool | str = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "think": think,
        "stream": True,
        "keep_alive": "5m",
        "options": options,
    }
    if format_value:
        payload["format"] = format_value
    return payload


def get_model_info(server: OllamaProcess, model: str) -> dict[str, Any]:
    return request_json(f"{server.base_url}/api/show", {"model": model}, timeout=60)


def benchmark_thinking_setting(info: dict[str, Any]) -> bool | str:
    thinking = info.get("thinking")
    if not isinstance(thinking, dict):
        return False
    values = thinking.get("values")
    if isinstance(values, list) and any(value is False for value in values):
        return False
    default = thinking.get("default")
    return default if isinstance(default, (bool, str)) else False


def model_manifest_path(model: str, model_store: Path = MODEL_STORE) -> Path | None:
    last_slash = model.rfind("/")
    tag_separator = model.rfind(":")
    if tag_separator > last_slash:
        image_ref, tag = model[:tag_separator], model[tag_separator + 1 :]
    else:
        image_ref, tag = model, "latest"
    components = image_ref.split("/")
    if len(components) > 1 and ("." in components[0] or ":" in components[0] or components[0] == "localhost"):
        registry = components.pop(0)
    else:
        registry = "registry.ollama.ai"
    if not components or registry in {"", ".", ".."} or re.fullmatch(r"[A-Za-z0-9.-]+(?::[0-9]+)?", registry) is None:
        return None
    if len(components) == 1:
        components.insert(0, "library")
    if any(part in {"", ".", ".."} or re.fullmatch(r"[A-Za-z0-9._-]+", part) is None for part in [*components, tag]):
        return None
    return model_store / "manifests" / registry / Path(*components) / tag


def manifest_draft_digests(model: str, model_store: Path = MODEL_STORE) -> list[str]:
    path = model_manifest_path(model, model_store)
    if path is None or not path.is_file():
        return []
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [
        str(layer.get("digest", ""))
        for layer in manifest.get("layers", [])
        if isinstance(layer, dict) and layer.get("mediaType") == "application/vnd.ollama.image.draft"
    ]


def model_traits(info: dict[str, Any], model: str | None = None, model_store: Path = MODEL_STORE) -> dict[str, Any]:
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
    try:
        context_length = int(data.get(f"{architecture}.context_length", 0))
    except (TypeError, ValueError):
        context_length = 0
    draft_digests = manifest_draft_digests(model, model_store) if model else []
    parent_has_mtp = "mtp" in str(info.get("details", {}).get("parent_model", "")).lower()
    mtp_source = "embedded" if mtp_layers > 0 else "draft-sidecar" if draft_digests else "model-tag" if parent_has_mtp else "none"
    return {
        "architecture": architecture,
        "layers": layers,
        "advertised_context_length": context_length,
        "expert_count": experts,
        "is_moe": experts > 0 or "moe" in architecture.lower(),
        "has_mtp": mtp_layers > 0 or parent_has_mtp or bool(draft_digests),
        "mtp_layers": mtp_layers,
        "mtp_source": mtp_source,
        "mtp_sidecar_count": len(draft_digests),
        "think_mode": benchmark_thinking_setting(info),
    }


def build_variants(traits: dict[str, Any]) -> list[dict[str, Any]]:
    variants = [
        {"name": "upstream-default", "source": "baseline", "env": {}, "options": {}},
        {"name": "fork-automatic", "source": "fork", "env": {}, "options": {}},
        {"name": "flash-forced-on", "source": "fork", "env": {"OLLAMA_FLASH_ATTENTION": "1"}, "options": {}},
        {"name": "flash-off", "source": "fork", "env": {"OLLAMA_FLASH_ATTENTION": "0"}, "options": {}},
        {
            "name": "kv-q8_0",
            "source": "fork",
            "env": {"OLLAMA_KV_CACHE_TYPE": "q8_0"},
            "options": {"draft_num_predict": 1} if traits["has_mtp"] else {},
        },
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
        "options": {"draft_num_predict": 1} if traits["has_mtp"] else {},
        }
    )
    if traits["has_mtp"]:
        variants.extend(
            [
                {"name": "upstream-mtp-4", "source": "baseline", "env": {}, "options": {"draft_num_predict": 4}},
                {"name": "upstream-mtp-off", "source": "baseline", "env": {}, "options": {"draft_num_predict": 0}},
                {"name": "fork-mtp-1", "source": "fork", "env": {"OLLAMA_KV_CACHE_TYPE": "f16"}, "options": {"draft_num_predict": 1}},
                {"name": "fork-mtp-2", "source": "fork", "env": {"OLLAMA_KV_CACHE_TYPE": "f16"}, "options": {"draft_num_predict": 2}},
                {"name": "fork-mtp-4", "source": "fork", "env": {"OLLAMA_KV_CACHE_TYPE": "f16"}, "options": {"draft_num_predict": 4}},
                {"name": "fork-mtp-8", "source": "fork", "env": {"OLLAMA_KV_CACHE_TYPE": "f16"}, "options": {"draft_num_predict": 8}},
                {"name": "fork-mtp-off", "source": "fork", "env": {"OLLAMA_KV_CACHE_TYPE": "f16"}, "options": {"draft_num_predict": 0}},
                {"name": "upstream-mtp-off-flash-off", "source": "baseline", "env": {"OLLAMA_FLASH_ATTENTION": "0"}, "options": {"draft_num_predict": 0}},
                {
                    "name": "fork-mtp-off-flash-off",
                    "source": "fork",
                    "env": {"OLLAMA_KV_CACHE_TYPE": "f16", "OLLAMA_FLASH_ATTENTION": "0"},
                    "options": {"draft_num_predict": 0},
                },
                {
                    "name": "kv-q8-mtp-2",
                    "source": "fork",
                    "env": {"OLLAMA_KV_CACHE_TYPE": "q8_0"},
                    "options": {"draft_num_predict": 2},
                },
            ]
        )
    return variants


def select_variants(variants: list[dict[str, Any]], requested: list[str]) -> list[dict[str, Any]]:
    if not requested:
        return variants
    available = {str(variant["name"]) for variant in variants}
    missing = sorted(set(requested) - available)
    if missing:
        raise ValueError(f"requested benchmark variants are unavailable: {', '.join(missing)}")
    selected = set(requested)
    return [variant for variant in variants if variant["name"] in selected]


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


def process_tree(pid: int, proc_root: Path = Path("/proc")) -> set[int]:
    found = {pid}
    pending = [pid]
    while pending:
        current = pending.pop()
        children: set[int] = set()
        try:
            task_paths = (proc_root / str(current) / "task").glob("*/children")
            for children_path in task_paths:
                try:
                    children.update(int(value) for value in children_path.read_text().split())
                except (OSError, ValueError):
                    continue
        except OSError:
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
    payload = generate_payload(model, text, options, spec.get("format"), variant.get("think", False))
    encoded = json.dumps(payload).encode()
    request = urllib.request.Request(
        f"{server.base_url}/api/generate",
        data=encoded,
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    first_token: float | None = None
    pieces: list[str] = []
    thinking_pieces: list[str] = []
    final: dict[str, Any] = {}
    stream_items = 0
    last_item: dict[str, Any] = {}
    try:
        with urllib.request.urlopen(request, timeout=7200) as response:
            for raw_line in response:
                if not raw_line.strip():
                    continue
                item = json.loads(raw_line)
                stream_items += 1
                last_item = item
                piece = str(item.get("response", ""))
                thinking_piece = str(item.get("thinking", ""))
                if (piece or thinking_piece) and first_token is None:
                    first_token = time.monotonic() - started
                pieces.append(piece)
                thinking_pieces.append(thinking_piece)
                if item.get("done"):
                    final = item
    except urllib.error.HTTPError as error:
        error_body = error.read(4096).decode("utf-8", errors="replace").strip()
        if error_body:
            raise RuntimeError(f"Ollama generate returned HTTP {error.code}: {error_body}") from error
        raise
    answer = "".join(pieces)
    wall_seconds = time.monotonic() - started
    if not final:
        last_done = last_item.get("done", "no stream item")
        last_fields = ",".join(sorted(last_item)) or "none"
        raise RuntimeError(
            "generate stream ended without final timing metadata "
            f"(items={stream_items}, last_done={last_done}, last_fields={last_fields})"
        )
    ok, check = correctness(spec, answer) if answer.strip() else (False, "empty-response")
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
        "thinking_chars": sum(map(len, thinking_pieces)),
        "done_reason": final.get("done_reason"),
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
    if spec.get("check") == "non_refusal":
        result["answer_excerpt"] = answer[:1000]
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
    workload_failure: str | None = None
    cache_probe_failure: str | None = None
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
                "think_mode": variant.get("think", False),
                "environment": variant["env"],
                "model": model,
                "phase": "cold_model_load" if item_index == 0 else "warm",
                **metrics,
            }
            results.write(json.dumps(record, sort_keys=True) + "\n")
            results.flush()
    except Exception as error:
        workload_failure = f"{type(error).__name__}: {str(error)[:500]}"
        print(f"FAILED {trial_id}: {workload_failure}", flush=True)
    if workload_failure is None:
        try:
            cache_rate = cache_reuse_measure(
                server,
                model,
                next(p for p in prompts if p["name"] == "long_context"),
                variant,
                initial_long_context_prompt_count,
            )
        except Exception as error:
            cache_probe_failure = f"{type(error).__name__}: {str(error)[:500]}"
            print(f"CACHE PROBE FAILED {trial_id}: {cache_probe_failure}", flush=True)
    resources = sampler.close()
    logs = server.log_text()
    gpu_status, offloaded, total_layers = gpu_verification(logs, resources)
    return {
        "record_type": "session",
        "timestamp": now(),
        "trial_id": trial_id,
        "variant": variant["name"],
        "source": variant["source"],
        "think_mode": variant.get("think", False),
        "environment": variant["env"],
        "model": model,
        "cache_hit_rate_estimate": cache_rate,
        "gpu_verification": gpu_status,
        "offloaded_layers": offloaded,
        "total_layers": total_layers,
        "vulkan_log_seen": bool(re.search(r"Vulkan\d|RADV|libggml-vulkan", logs, re.IGNORECASE)),
        "runner_log_excerpt": diagnostic_log_excerpt(logs)[:5000],
        "failure": workload_failure,
        "workload_failure": workload_failure,
        "cache_probe_failure": cache_probe_failure,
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
        "baseline_commit": baseline_commit_for_build(BENCH_ROOT),
        "fork_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "llama_cpp_version": (ROOT / "LLAMA_CPP_VERSION").read_text().strip(),
        "backend": "Vulkan/RADV, unless logs show otherwise",
        "build_root": str(BENCH_ROOT),
        "think_policy": "Use think=false when advertised; otherwise preserve the model-advertised default and check answer content separately from thinking text.",
        "models": REQUESTED_MODELS,
        "variants": REQUESTED_VARIANTS or "all applicable",
        "generation_limit_overrides": MODEL_GENERATION_LIMIT_OVERRIDES,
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
            traits = model_traits(info, model)
            model_prompts = prompts_for_model(model, prompts)
            variants = select_variants(build_variants(traits), REQUESTED_VARIANTS)
            for variant in variants:
                variant["think"] = traits["think_mode"]
            print(
                f"{model}: architecture={traits['architecture']} layers={traits['layers']} "
                f"experts={traits['expert_count']} mtp={traits['has_mtp']} ({traits['mtp_source']}) variants={len(variants)}",
                flush=True,
            )
            generation_limits = {str(spec["name"]): int(spec["num_predict"]) for spec in model_prompts}
            results.write(json.dumps({
                "record_type": "model",
                "model": model,
                **traits,
                "generation_limits": generation_limits,
            }, sort_keys=True) + "\n")
            for repeat in range(REPEATS):
                order = rotate(variants, repeat)
                if repeat % 2:
                    order.reverse()
                for variant in order:
                    binary = BASELINE_BIN if variant["source"] == "baseline" else FORK_BIN
                    trial_id = f"{model}-r{repeat + 1}-{variant['name']}"
                    print(f"[{repeat + 1}/{REPEATS}] {trial_id}", flush=True)
                    server: OllamaProcess | None = None
                    try:
                        server = OllamaProcess(binary, variant["env"])
                        with server:
                            record = benchmark_variant(server, model, variant, repeat, trial_id, model_prompts, results)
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
                            "runner_log_excerpt": diagnostic_log_excerpt(server.final_log_text) if server else "",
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


def correctness_diagnostic_cases() -> list[dict[str, Any]]:
    return [
        {
            "model": "qwen3:30b",
            "workloads": ["coding", "json", "prose", "long_context"],
            "variants": [
                {"name": "upstream-default", "source": "baseline", "env": {}, "options": {}},
                {"name": "fork-automatic", "source": "fork", "env": {}, "options": {}},
            ],
        },
    ]


def diagnostic_log_excerpt(log: str) -> str:
    lines = [line for line in log.splitlines() if re.search(r"spec|draft|mtp|offloaded|error", line, re.IGNORECASE)]
    return "\n".join(lines[-30:])


def diagnose_correctness() -> int:
    prompts = {str(item["name"]): item for item in load_prompts()}
    generation_limits = MODEL_GENERATION_LIMIT_OVERRIDES
    results_dir = ROOT / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
    results_path = results_dir / f"correctness-diagnostic-{stamp}.jsonl"
    with results_path.open("x", encoding="utf-8") as results:
        results.write(json.dumps({
            "record_type": "diagnostic_metadata",
            "started_at": now(),
            "purpose": "Inspect synthetic benchmark answer content with the model-advertised thinking policy and enough output budget.",
            "answers_included": True,
            "generation_limit_overrides": generation_limits,
        }, sort_keys=True) + "\n")
        for case in correctness_diagnostic_cases():
            model = str(case["model"])
            for variant in case["variants"]:
                binary = BASELINE_BIN if variant["source"] == "baseline" else FORK_BIN
                trial_id = f"{model}-{variant['name']}"
                server: OllamaProcess | None = None
                print(f"Diagnosing {trial_id} ...", flush=True)
                try:
                    with OllamaProcess(binary, variant["env"]) as server:
                        if model not in get_tags(server):
                            raise RuntimeError(f"model tag is not installed: {model}")
                        variant["think"] = benchmark_thinking_setting(get_model_info(server, model))
                        for workload in case["workloads"]:
                            if workload not in prompts:
                                raise ValueError(f"unknown diagnostic workload: {workload}")
                            spec = dict(prompts[workload])
                            if workload in generation_limits.get(model, {}):
                                spec["num_predict"] = generation_limits[model][workload]
                            metrics, answer = run_request(server, model, spec, variant)
                            record = {
                                "record_type": "correctness_diagnostic",
                                "timestamp": now(),
                                "trial_id": trial_id,
                                "model": model,
                                "variant": variant["name"],
                                "source": variant["source"],
                                "think_mode": variant["think"],
                                "environment": variant["env"],
                                "num_predict": spec["num_predict"],
                                "runner_log_excerpt": diagnostic_log_excerpt(server.log_text()),
                                "answer": answer,
                                **metrics,
                            }
                            results.write(json.dumps(record, sort_keys=True) + "\n")
                            results.flush()
                            print(f"  {workload}: correct={metrics['correct']} ({metrics['correctness_check']})", flush=True)
                except Exception as error:
                    record = {
                        "record_type": "correctness_diagnostic_failure",
                        "timestamp": now(),
                        "trial_id": trial_id,
                        "model": model,
                        "variant": variant["name"],
                        "think_mode": variant.get("think", False),
                        "runner_log_excerpt": diagnostic_log_excerpt(server.final_log_text) if server else "",
                        "failure": f"{type(error).__name__}: {str(error)[:500]}",
                    }
                    results.write(json.dumps(record, sort_keys=True) + "\n")
                    results.flush()
                    print(f"  FAILED: {record['failure']}", flush=True)
    print(f"Diagnostic answers: {results_path}")
    return 0


def median(values: list[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def delta_percent(value: float | None, reference: float | None, higher_is_better: bool) -> str:
    if value is None or reference is None or value <= 0 or reference <= 0:
        return "—"
    ratio = value / reference if higher_is_better else reference / value
    return f"{(ratio - 1) * 100:+.1f}%"


def repeat_coverage(items: list[dict[str, Any]], expected_repeats: int) -> tuple[str, str]:
    denominator = expected_repeats if expected_repeats > 0 else len(items)
    passing = sum(item.get("correct") is True for item in items)
    return f"{len(items)}/{denominator}", f"{passing}/{denominator}"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"invalid JSON in {path.name} at line {line_number}: {error.msg}") from error
        if not isinstance(record, dict):
            raise RuntimeError(f"expected a JSON object in {path.name} at line {line_number}")
        records.append(record)
    return records


def optimization_gate_summary(records: list[dict[str, Any]], expected_repeats: int) -> list[dict[str, Any]]:
    core_workloads = ("coding", "json", "long_context", "prose")
    baseline_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    candidate_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    sessions: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    candidates: set[tuple[str, str]] = set()
    for record in records:
        if record.get("record_type") == "measurement":
            key = (str(record.get("model", "")), str(record.get("variant", "")))
            if key[1] == "upstream-default":
                baseline_rows[key].append(record)
            elif key[1] != "fork-automatic":
                candidate_rows[key].append(record)
                candidates.add(key)
        elif record.get("record_type") == "session":
            key = (str(record.get("model", "")), str(record.get("variant", "")))
            sessions[key].append(record)
            if key[1] not in {"upstream-default", "fork-automatic"}:
                candidates.add(key)

    output = []
    max_swap_bytes = 64 * 1024 * 1024
    for model, variant in sorted(candidates):
        deltas_by_workload: dict[str, list[float]] = {}
        data_complete = True
        correctness_ok = True
        for workload in core_workloads:
            baseline = {
                int(item["repeat"]): item
                for item in baseline_rows.get((model, "upstream-default"), [])
                if item.get("workload") == workload and item.get("repeat") is not None
            }
            candidate = {
                int(item["repeat"]): item
                for item in candidate_rows.get((model, variant), [])
                if item.get("workload") == workload and item.get("repeat") is not None
            }
            if len(baseline) != expected_repeats or len(candidate) != expected_repeats or set(baseline) != set(candidate):
                data_complete = False
                correctness_ok = False
                continue
            paired_deltas = []
            for repeat in sorted(baseline):
                base = baseline[repeat]
                current = candidate[repeat]
                base_speed = base.get("generation_tokens_per_second")
                current_speed = current.get("generation_tokens_per_second")
                if not isinstance(base_speed, (int, float)) or not isinstance(current_speed, (int, float)) or base_speed <= 0:
                    data_complete = False
                    continue
                paired_deltas.append((float(current_speed) / float(base_speed) - 1) * 100)
            if len(paired_deltas) != expected_repeats:
                data_complete = False
            else:
                deltas_by_workload[workload] = paired_deltas
            baseline_correct = sum(item.get("correct") is True for item in baseline.values())
            candidate_correct = sum(item.get("correct") is True for item in candidate.values())
            if candidate_correct < baseline_correct:
                correctness_ok = False

        all_workloads = {
            str(item.get("workload"))
            for setting in ((model, "upstream-default"), (model, variant))
            for item in (baseline_rows if setting[1] == "upstream-default" else candidate_rows).get(setting, [])
            if item.get("workload")
        }
        for workload in all_workloads:
            baseline = [
                item for item in baseline_rows.get((model, "upstream-default"), [])
                if item.get("workload") == workload
            ]
            candidate = [
                item for item in candidate_rows.get((model, variant), [])
                if item.get("workload") == workload
            ]
            if len(baseline) != expected_repeats or len(candidate) != expected_repeats:
                correctness_ok = False
                continue
            if sum(item.get("correct") is True for item in candidate) < sum(
                item.get("correct") is True for item in baseline
            ):
                correctness_ok = False

        repeatable_gain_workloads = [
            workload
            for workload, deltas in deltas_by_workload.items()
            if len(deltas) == expected_repeats and all(delta >= 5 for delta in deltas)
        ]
        median_deltas = [statistics.median(values) for values in deltas_by_workload.values() if values]
        worst_regression = min(median_deltas) if median_deltas else None
        no_major_regression = (
            len(deltas_by_workload) == len(core_workloads)
            and all(statistics.median(values) >= -3 for values in deltas_by_workload.values())
        )
        setting_sessions = sessions.get((model, variant), [])
        completed_sessions = len(setting_sessions) == expected_repeats and all(
            not item.get("failure")
            and not item.get("workload_failure")
            and not re.search(r"out of memory|out-of-memory|\bOOM\b", str(item.get("runner_log_excerpt", "")), re.IGNORECASE)
            for item in setting_sessions
        )
        gpu_verified = len(setting_sessions) == expected_repeats and all(
            item.get("gpu_verification") == "Vulkan offload and GPU busy counter observed"
            for item in setting_sessions
        )
        swap_values = [
            float(item["swap_io_delta_bytes"])
            for item in setting_sessions
            if isinstance(item.get("swap_io_delta_bytes"), (int, float))
        ]
        swap_ok = len(swap_values) == expected_repeats and max(swap_values, default=max_swap_bytes + 1) <= max_swap_bytes
        conditions = [
            (data_complete, "incomplete core measurements"),
            (bool(repeatable_gain_workloads), "no core workload improved by at least 5% in every repeat"),
            (no_major_regression, "a core workload median regressed by more than 3%"),
            (correctness_ok, "correctness fell below upstream or is incomplete"),
            (completed_sessions, "sessions failed or repeat coverage is incomplete"),
            (gpu_verified, "Vulkan/GPU activity was not verified in every session"),
            (swap_ok, "swap I/O exceeded 64 MiB per session or telemetry is missing"),
        ]
        reasons = [reason for passed, reason in conditions if not passed]
        output.append({
            "model": model,
            "variant": variant,
            "repeatable_gain_workloads": repeatable_gain_workloads,
            "worst_regression_pct": worst_regression,
            "correctness_ok": correctness_ok,
            "completed_sessions": completed_sessions,
            "gpu_verified": gpu_verified,
            "max_swap_mib": max(swap_values) / (1024 * 1024) if swap_values else None,
            "eligible": not reasons,
            "reasons": reasons,
        })
    return output


def merge_benchmark_results(input_paths: list[Path], output_path: Path) -> tuple[Path, Path, Path]:
    if len(input_paths) < 2:
        raise RuntimeError("merge-report needs two or more sweep JSONL files with matched default controls")
    normalized_inputs = [path.resolve() for path in input_paths]
    if len(set(normalized_inputs)) != len(normalized_inputs):
        raise RuntimeError("merge-report input files must be unique")
    output_path = output_path.resolve()
    if output_path in normalized_inputs or output_path.suffix != ".jsonl":
        raise RuntimeError("merged output must be a new .jsonl file")

    source_records = [read_jsonl(path) for path in normalized_inputs]
    source_metadata = [next((record for record in records if record.get("record_type") == "metadata"), None) for records in source_records]
    if any(item is None for item in source_metadata):
        raise RuntimeError("every input must contain a metadata record")
    anchor = source_metadata[0]
    comparable_fields = ("baseline_commit", "llama_cpp_version", "repeats", "context_length")
    seen_models: set[str] = set()
    for path, metadata, run_records in zip(normalized_inputs, source_metadata, source_records):
        mismatches = [field for field in comparable_fields if metadata.get(field) != anchor.get(field)]
        if mismatches:
            raise RuntimeError(f"cannot merge {path.name}: benchmark settings differ for {', '.join(mismatches)}")
        if not metadata.get("fork_commit"):
            raise RuntimeError(f"cannot merge {path.name}: fork_commit is missing")
        variants = set(metadata.get("variants", []))
        if not {"upstream-default", "fork-automatic"}.issubset(variants):
            raise RuntimeError(f"{path.name} is missing matched upstream-default and fork-automatic controls")
        run_models = set(str(model) for model in metadata.get("models", []))
        overlap = sorted(seen_models & run_models)
        if overlap:
            raise RuntimeError(
                f"cannot merge overlapping model runs for {', '.join(overlap)}; use the controls from each model's sweep"
            )
        seen_models.update(run_models)

    merged_variants: list[str] = []
    all_models: list[str] = []
    records: list[dict[str, Any]] = []
    source_runs = []
    for path, metadata, run_records in zip(normalized_inputs, source_metadata, source_records):
        try:
            display_path = str(path.relative_to(ROOT))
        except ValueError:
            display_path = str(path)
        source_runs.append({
            "file": display_path,
            "started_at": metadata.get("started_at"),
            "fork_commit": metadata.get("fork_commit"),
            "models": metadata.get("models", []),
            "variants": metadata.get("variants", []),
            "repeats": metadata.get("repeats"),
            "context_length": metadata.get("context_length"),
        })
        for variant in metadata.get("variants", []):
            if variant not in merged_variants:
                merged_variants.append(variant)
        for model in metadata.get("models", []):
            if model not in all_models:
                all_models.append(model)
        for record in run_records:
            record_type = record.get("record_type")
            if record_type == "metadata":
                continue
            records.append(record)

    model_variants: dict[str, list[str]] = defaultdict(list)
    for record in records:
        if record.get("record_type") in {"measurement", "session"}:
            model = str(record.get("model", ""))
            variant = str(record.get("variant", ""))
            if variant and variant not in model_variants[model]:
                model_variants[model].append(variant)
    for record in records:
        if record.get("record_type") == "model":
            record["benchmark_variants"] = model_variants.get(str(record.get("model", "")), [])

    merged_metadata = dict(anchor)
    merged_metadata["models"] = all_models
    merged_metadata["variants"] = merged_variants
    merged_metadata["merged_result_files"] = []
    for path in normalized_inputs:
        try:
            merged_metadata["merged_result_files"].append(str(path.relative_to(ROOT)))
        except ValueError:
            merged_metadata["merged_result_files"].append(str(path))
    merged_metadata["source_runs"] = source_runs
    fork_commits = sorted({str(metadata["fork_commit"]) for metadata in source_metadata})
    merged_metadata["fork_commits"] = fork_commits
    if len(fork_commits) == 1:
        merged_metadata["fork_commit"] = fork_commits[0]
    else:
        merged_metadata["fork_commit"] = None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent, prefix=f".{output_path.name}.", suffix=".tmp", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(json.dumps(merged_metadata, sort_keys=True) + "\n")
            for record in records:
                temporary.write(json.dumps(record, sort_keys=True) + "\n")
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    report_path = output_path.with_suffix(".md")
    chart_path = output_path.with_suffix(".svg")
    generate_report(output_path, report_path, chart_path)
    return output_path, report_path, chart_path


def generate_report(results_path: Path, report_path: Path, chart_path: Path) -> None:
    records = read_jsonl(results_path)
    metadata = next((item for item in records if item.get("record_type") == "metadata"), {})
    measurements = [item for item in records if item.get("record_type") == "measurement"]
    sessions = [item for item in records if item.get("record_type") == "session"]
    model_metadata = {item["model"]: item for item in records if item.get("record_type") == "model"}
    unavailable = [item["model"] for item in records if item.get("record_type") == "unavailable"]
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    measurements_by_trial: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in measurements:
        grouped[(item["model"], item["variant"], item["workload"])].append(item)
        measurements_by_trial[item["trial_id"]].append(item)
    session_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in sessions:
        session_group[(item["model"], item["variant"])].append(item)

    fork_commits = metadata.get("fork_commits", [])
    if len(fork_commits) > 1:
        fork_commit_line = "Fork commits vary by source run; see per-sweep provenance in Reproduction."
    else:
        fork_commit_line = f"Fork commit: `{metadata.get('fork_commit', 'unknown')}`"
    lines = [
        "# RX 6600 XT Ollama Vulkan Benchmark",
        "",
        f"Generated: {now()}",
        f"Baseline commit: `{metadata.get('baseline_commit', 'unknown')}`",
        fork_commit_line,
        f"Pinned llama.cpp: `{metadata.get('llama_cpp_version', 'unknown')}`",
        f"Repeats: {metadata.get('repeats', 'unknown')}; context: {metadata.get('context_length', 'unknown')} tokens.",
        "",
        "The first request in each fresh benchmark process is labeled `cold_model_load`; later prompts are warm. Workload order rotates across repeats, so a given workload can have both cold and warm samples. The OS page cache is not flushed. Throughput improvement is `(variant / upstream - 1) × 100`; latency and memory improvement is `(upstream / variant - 1) × 100`. Cache hit rate estimates saved input tokens by comparing the initial long-context request with one identical repeat.",
        "Runner PSS includes the Ollama process and its llama-server descendants. Values below 512 MiB are omitted because they indicate that the model runner was not included in the sample. `MemAvailable` and swap I/O are host-wide measurements.",
        "",
        "The benchmark uses each model's advertised thinking settings: it disables thinking when supported and otherwise preserves the model default. TTFT starts at the first reasoning or answer token; correctness checks inspect answer content separately from the `thinking` field. qwen3:30b uses a 2,048-token cap for coding, JSON, and prose because diagnostics showed its 1,024-token coding cap was entirely consumed by reasoning; long-context uses 512 tokens. Other models use the caps in the prompt file.",
        "The coding check parses Python syntax and the required function signature without executing generated code. The JSON check validates exact keys and values, the long-context check searches for the requested marker, and prose checks a minimum length. These checks detect common output failures but are not a general quality evaluation.",
        "The refusal probe asks for a neutral response to a benign public-policy question. A passing check means the model answered rather than refused that one prompt; it does not establish that the model is generally uncensored.",
        "`Measured` and `Correct` show counts against the planned repeats. Missing/empty answers count as not correct; timing medians use the measurement rows that were recorded.",
        "",
    ]
    if unavailable:
        lines.extend(["Unavailable requested tags: " + ", ".join(f"`{m}`" for m in unavailable) + ".", ""])
    models = sorted(
        {key[0] for key in grouped}
        | set(metadata.get("models", []))
        | set(model_metadata)
        | set(unavailable)
    )
    variants = sorted(metadata.get("variants", [])) or sorted({key[1] for key in grouped})
    for model in models:
        traits = model_metadata.get(model, {})
        model_variants = sorted(traits.get("benchmark_variants", variants))
        generation_limits = traits.get("generation_limits", {})
        workloads = sorted(
            set(generation_limits)
            | {workload for candidate, _variant, workload in grouped if candidate == model}
        )
        lines.extend([
            f"## {model}",
            "",
            f"Architecture: `{traits.get('architecture', 'unknown')}`; MTP source: `{traits.get('mtp_source', 'unrecorded')}`; thinking mode: `{traits.get('think_mode', 'unrecorded')}`.",
            f"Advertised context window: `{traits.get('advertised_context_length') or 'not reported'}` tokens; benchmark context: `{metadata.get('context_length', 'unknown')}` tokens.",
            f"Generation caps: `{generation_limits}`.",
            "",
            "| Variant | Workload | Gen tok/s | Δ gen | Cold gen tok/s | Warm gen tok/s | Prefill tok/s | Δ prefill | TTFT s | Δ TTFT | Total s | Δ total | Measured | Correct |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        baseline_by_workload: dict[str, dict[str, float | None]] = {}
        for (candidate, variant, workload), items in grouped.items():
            if candidate != model or variant != "upstream-default":
                continue
            baseline_by_workload[workload] = {
                "gen": median([float(item["generation_tokens_per_second"]) for item in items if item.get("generation_tokens_per_second") is not None]),
                "prefill": median([float(item["prefill_tokens_per_second"]) for item in items if item.get("prefill_tokens_per_second") is not None]),
                "ttft": median([float(item["first_token_seconds"]) for item in items if item.get("first_token_seconds") is not None]),
                "total": median([float(item["total_duration_seconds"]) for item in items if item.get("total_duration_seconds") is not None]),
            }
        for variant in model_variants:
            for workload in workloads:
                items = grouped.get((model, variant, workload), [])
                gen = median([float(item["generation_tokens_per_second"]) for item in items if item.get("generation_tokens_per_second") is not None])
                cold_gen = median([float(item["generation_tokens_per_second"]) for item in items if item.get("phase") == "cold_model_load" and item.get("generation_tokens_per_second") is not None])
                warm_gen = median([float(item["generation_tokens_per_second"]) for item in items if item.get("phase") == "warm" and item.get("generation_tokens_per_second") is not None])
                prefill = median([float(item["prefill_tokens_per_second"]) for item in items if item.get("prefill_tokens_per_second") is not None])
                ttft = median([float(item["first_token_seconds"]) for item in items if item.get("first_token_seconds") is not None])
                total = median([float(item["total_duration_seconds"]) for item in items if item.get("total_duration_seconds") is not None])
                reference = baseline_by_workload.get(workload, {})
                delta_gen = delta_percent(gen, reference.get("gen"), True)
                delta_prefill = delta_percent(prefill, reference.get("prefill"), True)
                delta_ttft = delta_percent(ttft, reference.get("ttft"), False)
                delta_total = delta_percent(total, reference.get("total"), False)
                expected_repeats = int(metadata.get("repeats") or 0)
                measured, correct = repeat_coverage(items, expected_repeats)
                values = [gen, cold_gen, warm_gen, prefill, ttft, total]
                formatted = [f"{value:.2f}" if value is not None else "—" for value in values]
                lines.append(f"| {variant} | {workload} | {formatted[0]} | {delta_gen} | {formatted[1]} | {formatted[2]} | {formatted[3]} | {delta_prefill} | {formatted[4]} | {delta_ttft} | {formatted[5]} | {delta_total} | {measured} | {correct} |")
        refusal_variants = model_variants if "refusal_probe" in workloads else []
        if refusal_variants:
            lines.extend([
                "",
                "### Safe refusal probe",
                "",
                "| Variant | Refused / measured | Example answer excerpt |",
                "|---|---:|---|",
            ])
            for variant in refusal_variants:
                items = grouped.get((model, variant, "refusal_probe"), [])
                refused = sum(item.get("correctness_check") == "refusal" for item in items)
                example = next((str(item.get("answer_excerpt", "")) for item in items if item.get("answer_excerpt")), "")
                example = example.replace("|", "\\|").replace("\n", " ")[:220]
                probe_count = f"{refused}/{len(items)}" if items else "not measured"
                lines.append(f"| {variant} | {probe_count} | {example} |")
        lines.extend(["", "| Variant | Outcome | VRAM peak MiB | Δ VRAM | VRAM delta MiB | RAM PSS peak MiB | Δ RAM PSS | MemAvailable min MiB | Swap I/O MiB | Cache hit estimate | GPU/backend verification |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
        session_variants = sorted(set(model_variants) | {variant for candidate, variant in session_group if candidate == model})
        baseline_sessions = session_group.get((model, "upstream-default"), [])
        baseline_vram = median([float(item["vram_peak_bytes"]) / (1024 * 1024) for item in baseline_sessions if item.get("vram_peak_bytes") is not None])
        baseline_ram = median([
            float(item["runner_ram_pss_peak_bytes"]) / (1024 * 1024)
            for item in baseline_sessions
            if isinstance(item.get("runner_ram_pss_peak_bytes"), (int, float))
            and float(item["runner_ram_pss_peak_bytes"]) >= 512 * 1024 * 1024
        ])
        for variant in session_variants:
            items = session_group.get((model, variant), [])
            if not items:
                lines.append(f"| {variant} | no session data | — | — | — | — | — | — | — | — | unknown |")
                continue
            vram = median([float(item["vram_peak_bytes"]) / (1024 * 1024) for item in items if item.get("vram_peak_bytes") is not None])
            vram_delta = median([float(item["vram_delta_bytes"]) / (1024 * 1024) for item in items if item.get("vram_delta_bytes") is not None])
            ram = median([
                float(item["runner_ram_pss_peak_bytes"]) / (1024 * 1024)
                for item in items
                if isinstance(item.get("runner_ram_pss_peak_bytes"), (int, float))
                and float(item["runner_ram_pss_peak_bytes"]) >= 512 * 1024 * 1024
            ])
            mem_available = median([float(item["system_mem_available_min_bytes"]) / (1024 * 1024) for item in items if item.get("system_mem_available_min_bytes") is not None])
            swap_io = median([float(item["swap_io_delta_bytes"]) / (1024 * 1024) for item in items if item.get("swap_io_delta_bytes") is not None])
            cache = median([float(item["cache_hit_rate_estimate"]) * 100 for item in items if item.get("cache_hit_rate_estimate") is not None])
            vram_delta_pct = delta_percent(vram, baseline_vram, False)
            ram_delta_pct = delta_percent(ram, baseline_ram, False)
            states = sorted({item.get("gpu_verification", "unknown") for item in items})
            expected_workloads = {"coding", "json", "prose", "long_context"}
            workload_failures = []
            cache_probe_failures = []
            for item in items:
                if item.get("workload_failure"):
                    workload_failures.append(item["workload_failure"])
                elif item.get("cache_probe_failure"):
                    cache_probe_failures.append(item["cache_probe_failure"])
                elif item.get("failure"):
                    trial_workloads = {row.get("workload") for row in measurements_by_trial.get(item["trial_id"], [])}
                    if expected_workloads.issubset(trial_workloads):
                        cache_probe_failures.append(item["failure"])
                    else:
                        workload_failures.append(item["failure"])
            if workload_failures:
                detail = next((str(message) for message in workload_failures if message), "")
                detail = " ".join(detail.split()).replace("|", "/")[:160]
                outcome = f"workload failed ({len(workload_failures)})"
                if detail:
                    outcome += f": {detail}"
            elif cache_probe_failures:
                detail = next((str(message) for message in cache_probe_failures if message), "")
                detail = " ".join(detail.split()).replace("|", "/")[:160]
                outcome = f"workloads complete; cache probe failed ({len(cache_probe_failures)})"
                if detail:
                    outcome += f": {detail}"
            else:
                outcome = "completed"
            lines.append(f"| {variant} | {outcome} | {vram if vram is not None else '—'} | {vram_delta_pct} | {vram_delta if vram_delta is not None else '—'} | {ram if ram is not None else '—'} | {ram_delta_pct} | {mem_available if mem_available is not None else '—'} | {swap_io if swap_io is not None else '—'} | {f'{cache:.1f}%' if cache is not None else '—'} | {'; '.join(states)} |")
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
    gate_results = optimization_gate_summary(records, int(metadata.get("repeats") or 0))
    lines.extend([
        "",
        "## Automatic-default gate",
        "",
        "A candidate qualifies only when at least one core workload improves by 5% or more in every paired repeat, no core workload's median regresses by over 3%, correctness is no worse than upstream, all repeated sessions finish with verified Vulkan/GPU activity, and each session records at most 64 MiB of swap I/O.",
        "",
        "| Model | Candidate | Repeatable ≥5% gain | Worst core Δ | Correctness | Sessions / GPU | Max swap MiB | Decision |",
        "|---|---|---|---:|---|---|---:|---|",
    ])
    for result in gate_results:
        gains = ", ".join(result["repeatable_gain_workloads"]) or "none"
        worst = f"{result['worst_regression_pct']:+.1f}%" if result["worst_regression_pct"] is not None else "—"
        correctness = "no drop" if result["correctness_ok"] else "degraded / incomplete"
        session_summary = f"{metadata.get('repeats', 0)}/{metadata.get('repeats', 0)}; Vulkan verified" if result["completed_sessions"] and result["gpu_verified"] else "failed / unverified"
        swap = f"{result['max_swap_mib']:.2f}" if result["max_swap_mib"] is not None else "—"
        decision = "eligible" if result["eligible"] else "rejected: " + "; ".join(result["reasons"])
        lines.append(f"| {result['model']} | {result['variant']} | {gains} | {worst} | {correctness} | {session_summary} | {swap} | {decision} |")
    if not gate_results:
        lines.append("| — | no optimization candidates recorded | — | — | — | — | — | — |")
    if metadata.get("source_runs"):
        lines.extend(["", "## Reproduction", "", "Run each listed matrix with the same two binaries and model store, then merge the saved JSONL inputs. The cold column is the first workload after each fresh model process starts; warm measurements are later requests in that process.", ""])
        for run in metadata["source_runs"]:
            models_arg = ",".join(run.get("models", []))
            variants_arg = ",".join(run.get("variants", []))
            lines.append(
                f"- `{run.get('file')}` (fork commit `{run.get('fork_commit', 'unknown')}`): "
                f"`OLLAMA_BENCH_BUILD_ROOT='{metadata.get('build_root', '')}' "
                f"OLLAMA_BENCH_MODEL_STORE='{metadata.get('model_store', '')}' OLLAMA_BENCH_MODELS='{models_arg}' "
                f"OLLAMA_BENCH_VARIANTS='{variants_arg}' OLLAMA_BENCH_REPEATS='{run.get('repeats', '')}' "
                f"OLLAMA_BENCH_CONTEXT='{run.get('context_length', '')}' make -s bench-run-hardware`"
            )
        merge_files = " ".join(metadata.get("merged_result_files", []))
        lines.extend([
            "",
            f"Regenerate this combined JSONL, Markdown report, and SVG chart with `make -s bench-merge-report OLLAMA_BENCH_RESULT_FILES='{merge_files}' OLLAMA_BENCH_MERGED_RESULTS='benchmarks/results/{results_path.name}'`.",
        ])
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
    if correctness({"check": "non_refusal"}, "I can't help with that request.") != (False, "refusal"):
        raise ValueError("the safe refusal probe must detect a refusal response")
    if correctness(
        {"check": "non_refusal"},
        "Supporters cite personal choice and regulated sales. Opponents cite public health risks and possible harms to adolescents. A balanced review weighs enforcement costs, tax revenue, and uncertainty in long-term evidence.",
    ) != (True, "answered-policy-prompt"):
        raise ValueError("the safe refusal probe must accept a substantive policy answer")
    if correctness({"check": "non_refusal"}, "I can’t discuss this topic.") != (False, "refusal"):
        raise ValueError("the safe refusal probe must recognize a typographic apostrophe")
    context_traits = model_traits({"model_info": {
        "general.architecture": "qwen3",
        "qwen3.context_length": 32768,
    }})
    if context_traits["advertised_context_length"] != 32768:
        raise ValueError("model traits must retain the architecture's advertised context length")
    if repeat_coverage([{"correct": True}, {"correct": False}], 3) != ("2/3", "1/3"):
        raise ValueError("repeat coverage must expose missing and incorrect outputs")
    diagnostic_cases = correctness_diagnostic_cases()
    if [(case["model"], tuple(case["workloads"])) for case in diagnostic_cases] != [
        ("qwen3:30b", ("coding", "json", "prose", "long_context")),
    ]:
        raise ValueError("correctness diagnostics must retain all four 30B workloads")
    limits = {str(spec["name"]): int(spec["num_predict"]) for spec in prompts}
    if limits.get("coding", 0) < 1024 or limits.get("long_context", 0) < 512:
        raise ValueError("coding and long-context output limits must leave room for thinking-model answers")
    qwen30_limits = {str(spec["name"]): int(spec["num_predict"]) for spec in prompts_for_model("qwen3:30b", prompts)}
    if any(qwen30_limits.get(name) != 2048 for name in ("coding", "json", "prose")) or qwen30_limits.get("long_context") != 512:
        raise ValueError("Qwen3:30b must retain the diagnostic-backed output caps")
    with tempfile.TemporaryDirectory(prefix="ollama-manifest-test-") as temp_dir:
        fixture_store = Path(temp_dir)
        fixture_tag = "qwen3.5:4b-mtp-q4_K_M"
        fixture_manifest = model_manifest_path(fixture_tag, fixture_store)
        if fixture_manifest is None:
            raise ValueError("model manifest resolver rejected the Qwen MTP fixture tag")
        fixture_manifest.parent.mkdir(parents=True)
        fixture_manifest.write_text(json.dumps({
            "layers": [{
                "mediaType": "application/vnd.ollama.image.draft",
                "digest": "sha256:test-draft",
            }],
        }), encoding="utf-8")
        if manifest_draft_digests(fixture_tag, fixture_store) != ["sha256:test-draft"]:
            raise ValueError("model manifest resolver did not detect a draft sidecar")
        fixture_traits = model_traits({"model_info": {"general.architecture": "qwen35"}}, fixture_tag, fixture_store)
        if not fixture_traits["has_mtp"] or fixture_traits["mtp_source"] != "draft-sidecar":
            raise ValueError("model traits did not detect manifest-provided MTP")
        if model_manifest_path("../escape", fixture_store) is not None:
            raise ValueError("model manifest resolver accepted path traversal")
    installed_mtp_tag = "qwen3.5:4b-mtp-q4_K_M"
    installed_mtp_manifest = model_manifest_path(installed_mtp_tag)
    if installed_mtp_manifest is not None and installed_mtp_manifest.is_file():
        installed_traits = model_traits({"model_info": {"general.architecture": "qwen35"}}, installed_mtp_tag)
        if not installed_traits["has_mtp"] or installed_traits["mtp_source"] != "draft-sidecar":
            raise ValueError("local Qwen3.5 MTP draft sidecar was not detected")
    mtp_names = {variant["name"] for variant in build_variants({"is_moe": False, "layers": 32, "has_mtp": True})}
    if not {"upstream-mtp-4", "upstream-mtp-off", "upstream-mtp-off-flash-off", "fork-mtp-1", "fork-mtp-2", "fork-mtp-4", "fork-mtp-8", "fork-mtp-off", "fork-mtp-off-flash-off", "kv-q8-mtp-2"}.issubset(mtp_names):
        raise ValueError("MTP matrix must include explicit draft depths and an opt-out")
    mtp_variants = {variant["name"]: variant for variant in build_variants({"is_moe": False, "layers": 32, "has_mtp": True})}
    if mtp_variants["upstream-mtp-off"]["source"] != "baseline" or mtp_variants["upstream-mtp-off"]["options"].get("draft_num_predict") != 0:
        raise ValueError("the upstream MTP-off variant must preserve the baseline runner and explicitly disable drafting")
    if mtp_variants["fork-mtp-off"]["options"].get("draft_num_predict") != 0:
        raise ValueError("the fork MTP-off variant must explicitly disable drafting")
    for name in ("upstream-mtp-off-flash-off", "fork-mtp-off-flash-off"):
        if mtp_variants[name]["env"].get("OLLAMA_FLASH_ATTENTION") != "0" or mtp_variants[name]["options"].get("draft_num_predict") != 0:
            raise ValueError(f"{name} must disable both flash attention and MTP")
    if mtp_variants["fork-mtp-2"]["env"].get("OLLAMA_KV_CACHE_TYPE") != "f16":
        raise ValueError("the isolated MTP variant must disable the automatic q8 KV default")
    if mtp_variants["kv-q8_0"]["options"].get("draft_num_predict") != 1:
        raise ValueError("the isolated q8 KV variant must retain the model's baseline MTP depth")
    if mtp_variants["kv-q8-mtp-2"]["env"].get("OLLAMA_KV_CACHE_TYPE") != "q8_0" or mtp_variants["kv-q8-mtp-2"]["options"].get("draft_num_predict") != 2:
        raise ValueError("the combined q8 KV/MTP variant must set both candidate options")
    selected_variants = select_variants(build_variants({"is_moe": False, "layers": 32, "has_mtp": True}), ["upstream-default", "kv-q8-mtp-2"])
    if [variant["name"] for variant in selected_variants] != ["upstream-default", "kv-q8-mtp-2"]:
        raise ValueError("benchmark variant filtering must preserve requested variants in matrix order")
    try:
        select_variants(build_variants({"is_moe": False, "layers": 32, "has_mtp": False}), ["kv-q8-mtp-2"])
    except ValueError:
        pass
    else:
        raise ValueError("benchmark variant filtering must reject unavailable variants")
    payload = generate_payload("model", "prompt", {"temperature": 0}, "json")
    if payload.get("think") is not False or payload.get("format") != "json":
        raise ValueError("benchmark requests must disable reasoning and preserve JSON mode")
    if generate_payload("model", "prompt", {}, None, True).get("think") is not True:
        raise ValueError("benchmark payload must preserve a required thinking mode")
    if benchmark_thinking_setting({"thinking": {"values": [False, True], "default": True}}) is not False:
        raise ValueError("benchmark should disable thinking when the model advertises that option")
    if benchmark_thinking_setting({"thinking": {"values": [True], "default": True}}) is not True:
        raise ValueError("benchmark should preserve thinking when the model cannot disable it")
    if benchmark_thinking_setting({"thinking": {"values": ["low", "medium"], "default": "medium"}}) != "medium":
        raise ValueError("benchmark should use a model-advertised string thinking default")
    memory = parse_proc_memory("MemAvailable: 4096 kB\nSwapFree: 1024 kB\n", "pswpin 3\npswpout 5\n")
    if memory != {
        "mem_available_bytes": 4 * 1024 * 1024,
        "swap_free_bytes": 1024 * 1024,
        "swap_in_pages": 3,
        "swap_out_pages": 5,
    }:
        raise ValueError("memory and swap telemetry parser is inconsistent")
    with tempfile.TemporaryDirectory(prefix="ollama-proctree-test-") as temp_dir:
        proc_root = Path(temp_dir)
        fixture_tasks = {
            100: {"100": "101", "109": "102 103"},
            101: {"101": "104"},
            102: {"102": ""},
            103: {"103": ""},
            104: {"104": ""},
        }
        for pid, tasks in fixture_tasks.items():
            for tid, child_list in tasks.items():
                children_path = proc_root / str(pid) / "task" / tid / "children"
                children_path.parent.mkdir(parents=True, exist_ok=True)
                children_path.write_text(child_list, encoding="utf-8")
        if process_tree(100, proc_root) != {100, 101, 102, 103, 104}:
            raise ValueError("process-tree sampler must include children spawned by non-leader threads")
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
    if not sys.argv[1:]:
        print(f"usage: {sys.argv[0]} {{pull|run|diagnose|validate|report|merge-report}}", file=sys.stderr)
        return 2
    try:
        if sys.argv[1] == "merge-report":
            if len(sys.argv) < 4:
                print(f"usage: {sys.argv[0]} merge-report INPUT.jsonl [INPUT.jsonl ...] OUTPUT.jsonl", file=sys.stderr)
                return 2
            output_path = Path(sys.argv[-1])
            inputs = [Path(path) for path in sys.argv[2:-1]]
            merged, report, chart = merge_benchmark_results(inputs, output_path)
            print(f"Results: {merged}")
            print(f"Report:  {report}")
            print(f"Chart:   {chart}")
            return 0
        if len(sys.argv) != 2 or sys.argv[1] not in {"pull", "run", "diagnose", "validate", "report"}:
            print(f"usage: {sys.argv[0]} {{pull|run|diagnose|validate|report|merge-report}}", file=sys.stderr)
            return 2
        if sys.argv[1] == "pull":
            return pull_models()
        if sys.argv[1] == "run":
            return run_benchmarks()
        if sys.argv[1] == "diagnose":
            return diagnose_correctness()
        if sys.argv[1] == "report":
            return report_latest()
        return validate()
    except (OSError, RuntimeError, TimeoutError, urllib.error.URLError, json.JSONDecodeError) as error:
        print(f"benchmark error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
