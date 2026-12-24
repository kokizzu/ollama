#!/usr/bin/env python3
"""Run IFBench's released single-turn test set against RustingStrata."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time
from urllib import error, request


IFBENCH_REVISION = "36e538d6c7fd293a810c662db36f2e359f87855d"
DATASET_URL = (
    "https://raw.githubusercontent.com/allenai/IFBench/"
    f"{IFBENCH_REVISION}/ifbench/data/IFBench_test.jsonl"
)
DATASET_SHA256 = "a2bf7b8e7ed11d39c65b4ec781da8b99663ed0121f97033d70fcecb61f8a9d85"
EXPECTED_ROWS = 300
MODEL = "qwen3.5-2b-q4-k-m"
CONTEXT = 8192
TEMPERATURE = 0.0
TOP_P = 1.0
PROMPT_DELAY_S = 2.0
MAX_TOKENS = {"no-thinking": 4096, "thinking": 8192}
BENCH_FILE = Path("/home/kyz/.local/state/codex/benchmarks/rs-20261224/bench.py")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(data_dir):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination = data_dir / "IFBench_test.jsonl"
    if destination.exists() and sha256(destination) == DATASET_SHA256:
        print(f"verified existing dataset {destination} sha256={DATASET_SHA256}")
        return destination

    req = request.Request(DATASET_URL, headers={"User-Agent": "ollama-local-benchmark"})
    try:
        with request.urlopen(req, timeout=60) as response:
            payload = response.read()
    except error.URLError as exc:
        raise RuntimeError(f"could not fetch pinned IFBench dataset: {exc}") from exc
    digest = hashlib.sha256(payload).hexdigest()
    if digest != DATASET_SHA256:
        raise RuntimeError(f"IFBench dataset hash mismatch: got {digest}")
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_bytes(payload)
    os.chmod(temporary, 0o600)
    temporary.replace(destination)
    print(f"downloaded pinned IFBench dataset rows={len(read_jsonl(destination))} sha256={digest}")
    return destination


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid JSONL at {path}:{line_number}") from exc
    return rows


def write_row(path, row):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def build_checkers(item, registry):
    instruction_ids = item.get("instruction_id_list") or []
    kwargs_list = item.get("kwargs") or []
    if len(instruction_ids) != len(kwargs_list):
        raise ValueError("expected one kwargs object per instruction")
    if not instruction_ids:
        raise ValueError("prompt has no instructions")

    checkers = []
    for instruction_id, kwargs in zip(instruction_ids, kwargs_list):
        checker_type = registry.get(instruction_id)
        if checker_type is None:
            raise ValueError(f"unknown instruction: {instruction_id}")
        checker = checker_type(instruction_id)
        checker.build_description(**{key: value for key, value in kwargs.items() if value is not None})
        checkers.append(checker)
    return checkers


def score_prompt(item, response, registry):
    checkers = build_checkers(item, registry)
    instruction_passes = [bool(checker.check_following(response)) for checker in checkers]
    return {
        "instruction_passes": instruction_passes,
        "prompt_pass": all(instruction_passes),
    }


def response_is_scorable(response_row, metric_row):
    return bool(
        response_row
        and metric_row
        and not response_row.get("error")
        and not metric_row.get("error")
        and metric_row.get("finish_reason") != "length"
    )


def validate_dataset(data_dir):
    try:
        from ifbench import instructions_registry
    except ImportError as exc:
        raise RuntimeError("validation requires the pinned IFBench package (version 0.2.0)") from exc

    dataset_path = Path(data_dir) / "IFBench_test.jsonl"
    if not dataset_path.is_file() or sha256(dataset_path) != DATASET_SHA256:
        raise RuntimeError("pinned IFBench dataset missing or hash mismatch; run prepare")
    items = read_jsonl(dataset_path)
    if len(items) != EXPECTED_ROWS or len({item["key"] for item in items}) != EXPECTED_ROWS:
        raise RuntimeError(f"unexpected IFBench dataset shape: {len(items)} rows")
    instruction_count = 0
    for item in items:
        build_checkers(item, instructions_registry.INSTRUCTION_DICT)
        instruction_count += len(item["instruction_id_list"])
    print(json.dumps({
        "dataset_revision": IFBENCH_REVISION,
        "dataset_sha256": DATASET_SHA256,
        "rows": len(items),
        "instruction_checks": instruction_count,
        "registry_entries": len(instructions_registry.INSTRUCTION_DICT),
    }, indent=2))
    return len(items)


def load_bench():
    spec = importlib.util.spec_from_file_location("rs_bench", BENCH_FILE)
    if not spec or not spec.loader:
        raise RuntimeError(f"could not load benchmark support module {BENCH_FILE}")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    return bench


def output_paths(results_dir, mode, context=CONTEXT):
    results_dir = Path(results_dir)
    stem = f"rx6600xt-20261224-ifbench-{mode}-ctx{context}"
    return (
        results_dir / f"{stem}-responses.jsonl",
        results_dir / f"{stem}-metrics.jsonl",
        results_dir / f"{stem}-server.jsonl",
    )


def request_completion(url, api_model, prompt, mode):
    body = {
        "model": api_model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": prompt}],
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS[mode],
    }
    req = request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    started = time.monotonic()
    visible = []
    reasoning_chars = 0
    first = None
    last = None
    usage = {}
    finish = None
    try:
        response = request.urlopen(req, timeout=3600)
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail[:1000]}") from exc
    with response:
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            event = line[5:].strip()
            if event == "[DONE]":
                break
            chunk = json.loads(event)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            content = delta.get("content", "") or ""
            reasoning = delta.get("reasoning_content", "") or ""
            if content or reasoning:
                now = time.monotonic()
                first = first or now
                last = now
            if content:
                visible.append(content)
            reasoning_chars += len(reasoning)
    ended = time.monotonic()
    return {
        "response": "".join(visible),
        "reasoning_chars": reasoning_chars,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "ttft_s": first - started if first else None,
        "total_s": ended - started,
        "decode_tok_s": (
            usage.get("completion_tokens") / (last - first)
            if usage.get("completion_tokens") and first and last and last > first
            else None
        ),
        "finish_reason": finish,
    }


def run(data_dir, results_dir, mode, limit=None, context=CONTEXT):
    if mode not in MAX_TOKENS:
        raise ValueError(f"unsupported mode: {mode}")
    dataset_path = Path(data_dir) / "IFBench_test.jsonl"
    if not dataset_path.is_file() or sha256(dataset_path) != DATASET_SHA256:
        raise RuntimeError("pinned IFBench dataset missing or hash mismatch; run prepare")
    items = read_jsonl(dataset_path)
    if len(items) != EXPECTED_ROWS or len({item["key"] for item in items}) != EXPECTED_ROWS:
        raise RuntimeError(f"unexpected IFBench dataset shape: {len(items)} rows")
    if limit is not None:
        items = items[:limit]

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    responses_path, metrics_path, server_path = output_paths(results_dir, mode, context)
    completed = {row["key"] for row in read_jsonl(responses_path)}
    todo = [item for item in items if item["key"] not in completed]
    print(
        f"IFBench mode={mode}: dataset={len(items)}, already_complete={len(items)-len(todo)}, remaining={len(todo)}",
        flush=True,
    )
    if not todo:
        return score(data_dir, results_dir, mode, limit, context)

    bench = load_bench()
    bench.headroom(MODEL, context)
    server = bench.start_server(MODEL, context, mode == "thinking", False)
    proc, log_file, thread, stop, peak, url, api_model, startup_s, log_path = server
    print(f"server_ready model={api_model} startup_s={startup_s:.2f} log={log_path}", flush=True)
    begun = time.monotonic()
    last_start = None
    fatal_server_exit = False
    try:
        for index, item in enumerate(todo, 1):
            if last_start is not None:
                delay = PROMPT_DELAY_S - (time.monotonic() - last_start)
                if delay > 0:
                    time.sleep(delay)
            last_start = time.monotonic()
            question_started = time.monotonic()
            try:
                result = request_completion(url, api_model, item["prompt"], mode)
                failure = None
            except Exception as exc:
                result = {
                    "response": "",
                    "reasoning_chars": 0,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "cached_tokens": None,
                    "ttft_s": None,
                    "total_s": time.monotonic() - question_started,
                    "decode_tok_s": None,
                    "finish_reason": "error",
                }
                failure = f"{type(exc).__name__}: {exc}"
                fatal_server_exit = proc.poll() is not None
            write_row(responses_path, {
                "key": item["key"],
                "prompt": item["prompt"],
                "response": result["response"],
                "error": failure,
            })
            write_row(metrics_path, {
                "key": item["key"],
                "sampling": {
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                    "max_tokens": MAX_TOKENS[mode],
                },
                "context": context,
                "mode": mode,
                "task_seconds": time.monotonic() - question_started,
                "error": failure,
                **result,
            })
            if index == 1 or index % 25 == 0 or index == len(todo):
                print(
                    f"progress {index}/{len(todo)} elapsed_s={time.monotonic()-begun:.1f} "
                    f"key={item['key']} tokens={result['completion_tokens']} error={failure}",
                    flush=True,
                )
            if fatal_server_exit:
                raise RuntimeError("benchmark server exited after a request failure; inspect its log before resuming")
    finally:
        stop_result = bench.stop_server(proc, log_file, thread, stop, peak, log_path)
        write_row(server_path, {"mode": mode, "context": context, "startup_s": startup_s, **stop_result})
        print(
            f"server_stopped peak_rss={stop_result['peak_rss_bytes']} "
            f"peak_vram={stop_result['peak_device_vram_bytes']} "
            f"gpu_busy={stop_result['peak_gpu_busy_percent']}",
            flush=True,
        )
    return score(data_dir, results_dir, mode, limit, context)


def score(data_dir, results_dir, mode, limit=None, context=CONTEXT):
    try:
        from ifbench import instructions_registry
    except ImportError as exc:
        raise RuntimeError("scoring requires the pinned IFBench package (version 0.2.0)") from exc

    dataset_path = Path(data_dir) / "IFBench_test.jsonl"
    items = read_jsonl(dataset_path)
    if limit is not None:
        items = items[:limit]
    responses_path, metrics_path, _ = output_paths(results_dir, mode, context)
    response_rows = read_jsonl(responses_path)
    metric_rows = read_jsonl(metrics_path)
    response_map = {row["key"]: row for row in response_rows}
    metrics = {row["key"]: row for row in metric_rows}
    if len(response_map) != len(response_rows) or len(metrics) != len(metric_rows):
        raise RuntimeError("Duplicate IFBench response or metric keys")
    sample_scores = []
    instruction_passes = []
    latencies = []
    decode_rates = []
    errors = 0
    capped = 0
    attempted = 0
    scored = 0
    instruction_count = 0
    for item in items:
        row = response_map.get(item["key"])
        metric = metrics.get(item["key"])
        if row is not None and metric is not None:
            attempted += 1
        if metric is not None and metric.get("finish_reason") == "length":
            capped += 1
        if not response_is_scorable(row, metric):
            if row is None or metric is None or (row and row.get("error")) or (metric and metric.get("error")):
                errors += 1
            sample_scores.append(False)
            instruction_passes.extend([False] * len(item["instruction_id_list"]))
            continue
        try:
            result = score_prompt(item, row["response"], instructions_registry.INSTRUCTION_DICT)
        except (KeyError, TypeError, ValueError):
            errors += 1
            sample_scores.append(False)
            instruction_passes.extend([False] * len(item["instruction_id_list"]))
            continue
        scored += 1
        instruction_count += len(result["instruction_passes"])
        sample_scores.append(result["prompt_pass"])
        instruction_passes.extend(result["instruction_passes"])
        latencies.append(metric["total_s"])
        if metric.get("decode_tok_s") is not None:
            decode_rates.append(metric["decode_tok_s"])
    complete = (
        set(response_map) == {item["key"] for item in items}
        and set(metrics) == {item["key"] for item in items}
    )
    passed = sum(sample_scores)
    summary = {
        "benchmark": "IFBench",
        "dataset_revision": IFBENCH_REVISION,
        "mode": mode,
        "context": context,
        "samples_expected": len(items),
        "samples_attempted": attempted,
        "samples_scored": scored,
        "errors": errors,
        "output_cap_failures": capped,
        "prompt_loose_accuracy": passed / len(sample_scores) if complete and sample_scores else None,
        "partial_prompt_accuracy": passed / attempted if attempted else None,
        "prompt_passes": passed,
        "instruction_accuracy": (
            sum(instruction_passes) / len(instruction_passes) if complete and instruction_passes else None
        ),
        "instructions_scored": instruction_count,
        "instructions_expected": sum(len(item["instruction_id_list"]) for item in items),
        "median_latency_s": statistics.median(latencies) if latencies else None,
        "median_decode_tok_s": statistics.median(decode_rates) if decode_rates else None,
        "output_cap": MAX_TOKENS[mode],
        "complete": complete,
    }
    print(json.dumps(summary, indent=2))
    return summary


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "validate", "run", "score"))
    parser.add_argument("--mode", choices=tuple(MAX_TOKENS), default="thinking")
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--data-dir", default="benchmarks/results/ifbench-20261224/data")
    parser.add_argument("--results-dir", default="benchmarks/results")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data_dir)
    elif args.command == "validate":
        validate_dataset(args.data_dir)
    elif args.command == "run":
        run(args.data_dir, args.results_dir, args.mode, args.limit, args.context)
    else:
        score(args.data_dir, args.results_dir, args.mode, args.limit, args.context)


if __name__ == "__main__":
    main()
