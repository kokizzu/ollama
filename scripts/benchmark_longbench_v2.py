#!/usr/bin/env python3
"""Run the official LongBench v2 zero-shot and two-stage CoT protocols."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time
from urllib import error, request


LONGBENCH_CODE_REVISION = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
DATASET_REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
DATASET_SHA256 = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
DATASET_URL = (
    "https://huggingface.co/datasets/THUDM/LongBench-v2/resolve/"
    f"{DATASET_REVISION}/data.json?download=true"
)
TOKENIZER_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
TOKENIZER_URL = (
    "https://huggingface.co/Qwen/Qwen3.5-2B/resolve/"
    f"{TOKENIZER_REVISION}/tokenizer.json?download=true"
)
EXPECTED_ROWS = 503
MODEL = "qwen3.5-2b-q4-k-m"
CONTEXT = 16384
TEMPERATURE = 0.1
TOP_P = 1.0
PROMPT_DELAY_S = 2.0
ANSWER_MAX_TOKENS = {"no-thinking": 128, "cot": 128}
COT_MAX_TOKENS = 1024
PROMPT_RESERVE_TOKENS = 256
NO_COT_TEMPLATE = '''Please read the following text and answer the question below.

<text>
$DOC$
</text>

What is the correct answer to this question: $Q$
Choices:
(A) $C_A$
(B) $C_B$
(C) $C_C$
(D) $C_D$

Format your response as follows: "The correct answer is (insert answer here)"'''
COT_TEMPLATE = '''Please read the following text and answer the questions below.

<text>
$DOC$
</text>

What is the correct answer to this question: $Q$
Choices:
(A) $C_A$
(B) $C_B$
(C) $C_C$
(D) $C_D$

Let’s think step by step:'''
COT_ANSWER_TEMPLATE = '''Please read the following text and answer the questions below.

The text is too long and omitted here.

What is the correct answer to this question: $Q$
Choices:
(A) $C_A$
(B) $C_B$
(C) $C_C$
(D) $C_D$

Let’s think step by step: $COT$

Based on the above, what is the single, most likely answer choice? Format your response as follows: "The correct answer is (insert answer here)".'''
BENCH_FILE = Path("/home/kyz/.local/state/codex/benchmarks/rs-20261224/bench.py")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_file(url, destination, expected_sha256):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if destination.exists() and sha256(destination) == expected_sha256:
        return destination

    req = request.Request(url, headers={"User-Agent": "ollama-local-benchmark"})
    digest = hashlib.sha256()
    temporary = None
    try:
        with request.urlopen(req, timeout=600) as response:
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".download-", delete=False) as out:
                temporary = Path(out.name)
                for block in iter(lambda: response.read(4 * 1024 * 1024), b""):
                    digest.update(block)
                    out.write(block)
                out.flush()
                os.fsync(out.fileno())
        if digest.hexdigest() != expected_sha256:
            raise RuntimeError(f"SHA-256 mismatch for {destination.name}: {digest.hexdigest()}")
        os.chmod(temporary, 0o600)
        temporary.replace(destination)
    except error.URLError as exc:
        raise RuntimeError(f"could not download {destination.name}: {exc}") from exc
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return destination


def load_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def prepare(data_dir, tokenizer_path):
    data_dir = Path(data_dir)
    dataset = download_file(DATASET_URL, data_dir / "data.json", DATASET_SHA256)
    tokenizer = download_file(TOKENIZER_URL, tokenizer_path, TOKENIZER_SHA256)
    rows = load_json(dataset)
    if len(rows) != EXPECTED_ROWS or len({row["_id"] for row in rows}) != EXPECTED_ROWS:
        raise RuntimeError(f"unexpected LongBench v2 dataset shape: {len(rows)} rows")
    print(json.dumps({
        "dataset_revision": DATASET_REVISION,
        "dataset_sha256": DATASET_SHA256,
        "rows": len(rows),
        "tokenizer_revision": TOKENIZER_REVISION,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "tokenizer_bytes": tokenizer.stat().st_size,
    }, indent=2))


def format_prompt(template, item):
    replacements = {
        "$DOC$": item["context"].strip(),
        "$Q$": item["question"].strip(),
        "$C_A$": item["choice_A"].strip(),
        "$C_B$": item["choice_B"].strip(),
        "$C_C$": item["choice_C"].strip(),
        "$C_D$": item["choice_D"].strip(),
        "$COT$": item.get("cot", "").strip(),
    }
    for marker, value in replacements.items():
        template = template.replace(marker, value)
    return template


def encode_ids(tokenizer, prompt):
    if hasattr(tokenizer, "encode"):
        return tokenizer.encode(prompt).ids
    if hasattr(tokenizer, "encode_batch"):
        encodings = tokenizer.encode_batch([prompt])
        if encodings:
            return encodings[0].ids
        return []
    methods = sorted(name for name in dir(tokenizer) if not name.startswith("_"))
    raise TypeError(
        f"unsupported tokenizer API {type(tokenizer).__module__}.{type(tokenizer).__name__}: "
        f"{methods}"
    )


def truncate_prompt(tokenizer, prompt, max_tokens):
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    token_ids = encode_ids(tokenizer, prompt)
    original_tokens = len(token_ids)
    if original_tokens <= max_tokens:
        return prompt, original_tokens, original_tokens, False
    head_tokens = max_tokens // 2
    kept_ids = token_ids[:head_tokens] + token_ids[-(max_tokens - head_tokens):]
    return tokenizer.decode(kept_ids, skip_special_tokens=True), original_tokens, len(kept_ids), True


def extract_answer(response):
    response = response.replace("*", "")
    match = re.search(r"The correct answer is \(([A-D])\)", response)
    if match:
        return match.group(1)
    match = re.search(r"The correct answer is ([A-D])", response)
    return match.group(1) if match else None


def answer_is_correct(prediction, answer, finish_reason, cot_finish_reason=None):
    return (
        finish_reason == "stop"
        and (cot_finish_reason is None or cot_finish_reason == "stop")
        and prediction is not None
        and prediction == answer
    )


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


def replace_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".checkpoint-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def reconcile_checkpoints(responses_path, metrics_path):
    response_rows = read_jsonl(responses_path)
    metric_rows = read_jsonl(metrics_path)
    response_ids = [row["_id"] for row in response_rows]
    metric_ids = [row["_id"] for row in metric_rows]
    if len(response_ids) != len(set(response_ids)) or len(metric_ids) != len(set(metric_ids)):
        raise RuntimeError("duplicate LongBench v2 response or metric keys")
    complete = set(response_ids) & set(metric_ids)
    if len(complete) != len(response_rows):
        replace_jsonl(responses_path, (row for row in response_rows if row["_id"] in complete))
    if len(complete) != len(metric_rows):
        replace_jsonl(metrics_path, (row for row in metric_rows if row["_id"] in complete))
    return complete


def output_paths(results_dir, mode, context):
    results_dir = Path(results_dir)
    stem = f"rx6600xt-20261224-longbench-v2-{mode}-ctx{context}"
    return (
        results_dir / f"{stem}-responses.jsonl",
        results_dir / f"{stem}-metrics.jsonl",
        results_dir / f"{stem}-server.jsonl",
    )


def load_bench():
    spec = importlib.util.spec_from_file_location("rs_bench", BENCH_FILE)
    if not spec or not spec.loader:
        raise RuntimeError(f"could not load benchmark helper {BENCH_FILE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def request_completion(url, api_model, prompt, max_tokens):
    body = {
        "model": api_model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": prompt}],
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": max_tokens,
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
    completion_tokens = usage.get("completion_tokens")
    return {
        "response": "".join(visible),
        "reasoning_chars": reasoning_chars,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": completion_tokens,
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "ttft_s": first - started if first else None,
        "total_s": ended - started,
        "decode_s": last - first if first and last and last > first else None,
        "decode_tok_s": (
            completion_tokens / (last - first)
            if completion_tokens and first and last and last > first
            else None
        ),
        "finish_reason": finish,
    }


def run(data_dir, tokenizer_path, results_dir, mode, context):
    from tokenizers import Tokenizer

    dataset_path = Path(data_dir) / "data.json"
    tokenizer_path = Path(tokenizer_path)
    if not dataset_path.is_file() or sha256(dataset_path) != DATASET_SHA256:
        raise RuntimeError("pinned LongBench v2 dataset missing or hash mismatch; run prepare")
    if not tokenizer_path.is_file() or sha256(tokenizer_path) != TOKENIZER_SHA256:
        raise RuntimeError("pinned Qwen tokenizer missing or hash mismatch; run prepare")
    rows = load_json(dataset_path)
    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(f"unexpected LongBench v2 dataset shape: {len(rows)} rows")
    tokenizer = Tokenizer.from_file(str(tokenizer_path)).compile()
    responses_path, metrics_path, server_path = output_paths(results_dir, mode, context)
    completed = reconcile_checkpoints(responses_path, metrics_path)
    todo = [row for row in rows if row["_id"] not in completed]
    print(
        f"LongBench v2 mode={mode} context={context}: test={len(rows)}, "
        f"already_complete={len(rows)-len(todo)}, remaining={len(todo)}",
        flush=True,
    )
    if not todo:
        return score(data_dir, results_dir, mode, context)

    prompt_output_reserve = COT_MAX_TOKENS if mode == "cot" else ANSWER_MAX_TOKENS[mode]
    max_input_tokens = context - prompt_output_reserve - PROMPT_RESERVE_TOKENS
    if max_input_tokens <= 0:
        raise ValueError("context must leave room for output and prompt reserve")
    bench = load_bench()
    bench.headroom(MODEL, context)
    # The benchmark's CoT setting uses explicit two-stage prompts. Keep native
    # hidden thinking disabled so the run follows that public protocol.
    server = bench.start_server(MODEL, context, False, False)
    proc, log_file, thread, stop, peak, url, api_model, startup_s, log_path = server
    print(f"server_ready model={api_model} startup_s={startup_s:.2f} log={log_path}", flush=True)
    begun = time.monotonic()
    last_start = None
    try:
        for index, item in enumerate(todo, 1):
            if last_start is not None:
                delay = PROMPT_DELAY_S - (time.monotonic() - last_start)
                if delay > 0:
                    time.sleep(delay)
            last_start = time.monotonic()
            template = COT_TEMPLATE if mode == "cot" else NO_COT_TEMPLATE
            original_prompt = format_prompt(template, item)
            prompt, original_tokens, input_tokens, truncated = truncate_prompt(
                tokenizer, original_prompt, max_input_tokens
            )
            started = time.monotonic()
            cot_result = None
            answer_prompt_tokens = None
            answer_input_tokens = None
            answer_truncated = False
            try:
                if mode == "cot":
                    cot_result = request_completion(
                        url, api_model, prompt, COT_MAX_TOKENS
                    )
                    answer_prompt = format_prompt(
                        COT_ANSWER_TEMPLATE,
                        {**item, "cot": cot_result["response"]},
                    )
                    answer_prompt, answer_prompt_tokens, answer_input_tokens, answer_truncated = (
                        truncate_prompt(
                            tokenizer,
                            answer_prompt,
                            context - ANSWER_MAX_TOKENS[mode] - PROMPT_RESERVE_TOKENS,
                        )
                    )
                    answer_result = request_completion(
                        url, api_model, answer_prompt, ANSWER_MAX_TOKENS[mode]
                    )
                    result = {
                        **answer_result,
                        "total_s": cot_result["total_s"] + answer_result["total_s"],
                        "decode_s": (cot_result["decode_s"] or 0)
                        + (answer_result["decode_s"] or 0),
                        "completion_tokens": (cot_result["completion_tokens"] or 0)
                        + (answer_result["completion_tokens"] or 0),
                        "prompt_tokens": (cot_result["prompt_tokens"] or 0)
                        + (answer_result["prompt_tokens"] or 0),
                        "cached_tokens": (cot_result["cached_tokens"] or 0)
                        + (answer_result["cached_tokens"] or 0),
                        "ttft_s": cot_result["ttft_s"],
                        "answer_ttft_s": answer_result["ttft_s"],
                        "cot_completion_tokens": cot_result["completion_tokens"],
                        "cot_total_s": cot_result["total_s"],
                        "cot_decode_tok_s": cot_result["decode_tok_s"],
                        "cot_finish_reason": cot_result["finish_reason"],
                        "answer_completion_tokens": answer_result["completion_tokens"],
                        "answer_total_s": answer_result["total_s"],
                        "answer_decode_tok_s": answer_result["decode_tok_s"],
                        "decode_tok_s": (
                            ((cot_result["completion_tokens"] or 0)
                             + (answer_result["completion_tokens"] or 0))
                            / ((cot_result["decode_s"] or 0)
                               + (answer_result["decode_s"] or 0))
                            if (cot_result["decode_s"] or 0)
                            + (answer_result["decode_s"] or 0) > 0
                            else None
                        ),
                    }
                else:
                    result = request_completion(
                        url, api_model, prompt, ANSWER_MAX_TOKENS[mode]
                    )
                pred = extract_answer(result["response"])
                failure = None
            except Exception as exc:
                result = {
                    "response": "",
                    "reasoning_chars": 0,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "cached_tokens": None,
                    "ttft_s": None,
                    "total_s": time.monotonic() - started,
                    "decode_s": None,
                    "decode_tok_s": None,
                    "finish_reason": "error",
                }
                pred = None
                failure = f"{type(exc).__name__}: {exc}"
                if proc.poll() is not None:
                    raise RuntimeError("benchmark server exited after a request failure; inspect its log") from exc
            write_row(responses_path, {
                "_id": item["_id"],
                "domain": item["domain"],
                "sub_domain": item["sub_domain"],
                "difficulty": item["difficulty"],
                "length": item["length"],
                "answer": item["answer"],
                "pred": pred,
                "response": result["response"],
                "chain_of_thought": cot_result["response"] if cot_result else None,
                "error": failure,
            })
            write_row(metrics_path, {
                "_id": item["_id"],
                "mode": mode,
                "context": context,
                "original_prompt_tokens": original_tokens,
                "input_tokens": input_tokens,
                "truncated": truncated,
                "answer_prompt_tokens": answer_prompt_tokens,
                "answer_input_tokens": answer_input_tokens,
                "answer_truncated": answer_truncated,
                "sampling": {
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                    "cot_max_tokens": COT_MAX_TOKENS if mode == "cot" else None,
                    "answer_max_tokens": ANSWER_MAX_TOKENS[mode],
                },
                "correct": answer_is_correct(
                    pred,
                    item["answer"],
                    result["finish_reason"],
                    cot_result["finish_reason"] if cot_result else None,
                ),
                "cot_finish_reason": (
                    cot_result["finish_reason"] if cot_result else None
                ),
                "error": failure,
                **{key: value for key, value in result.items() if key != "response"},
            })
            if index == 1 or index % 25 == 0 or index == len(todo):
                print(
                    f"progress {index}/{len(todo)} elapsed_s={time.monotonic()-begun:.1f} "
                    f"id={item['_id']} pred={pred} answer={item['answer']} "
                    f"tokens={result['completion_tokens']} truncated={truncated} error={failure}",
                    flush=True,
                )
    finally:
        stop_result = bench.stop_server(proc, log_file, thread, stop, peak, log_path)
        write_row(server_path, {"mode": mode, "context": context, "startup_s": startup_s, **stop_result})
        print(
            f"server_stopped peak_rss={stop_result['peak_rss_bytes']} "
            f"peak_vram={stop_result['peak_device_vram_bytes']} "
            f"gpu_busy={stop_result['peak_gpu_busy_percent']}",
            flush=True,
        )
    return score(data_dir, results_dir, mode, context)


def score(data_dir, results_dir, mode, context):
    rows = load_json(Path(data_dir) / "data.json")
    expected = {row["_id"] for row in rows}
    responses_path, metrics_path, _ = output_paths(results_dir, mode, context)
    response_rows = read_jsonl(responses_path)
    metric_rows = read_jsonl(metrics_path)
    responses = {row["_id"]: row for row in response_rows}
    metrics = {row["_id"]: row for row in metric_rows}
    if len(responses) != len(response_rows) or len(metrics) != len(metric_rows):
        raise RuntimeError("duplicate LongBench v2 response or metric keys")
    complete = set(responses) == expected and set(metrics) == expected
    correct = sum(
        bool(
            not responses[key].get("error")
            and key in metrics
            and not metrics[key].get("error")
            and answer_is_correct(
                responses[key].get("pred"),
                responses[key].get("answer"),
                metrics[key].get("finish_reason"),
                metrics[key].get("cot_finish_reason"),
            )
        )
        for key in responses
    )
    by_group = {}
    for item in rows:
        response = responses.get(item["_id"])
        metric = metrics.get(item["_id"])
        is_correct = bool(
            response
            and metric
            and not response.get("error")
            and not metric.get("error")
            and answer_is_correct(
                response.get("pred"),
                item["answer"],
                metric.get("finish_reason"),
                metric.get("cot_finish_reason"),
            )
        )
        for name, value in (
            ("domain", item["domain"]),
            ("difficulty", item["difficulty"]),
            ("length", item["length"]),
        ):
            entry = by_group.setdefault(f"{name}:{value}", {"correct": 0, "total": 0})
            entry["total"] += 1
            entry["correct"] += is_correct
    for entry in by_group.values():
        entry["accuracy"] = entry["correct"] / entry["total"] if entry["total"] else None
    cap_failures = sum(
        row.get("finish_reason") == "length"
        or row.get("cot_finish_reason") == "length"
        for row in metric_rows
    )
    errors = sum(row.get("error") is not None for row in response_rows)
    latencies = [row["total_s"] for row in metric_rows]
    rates = [row["decode_tok_s"] for row in metric_rows if row.get("decode_tok_s") is not None]
    summary = {
        "benchmark": "LongBench v2",
        "dataset_revision": DATASET_REVISION,
        "code_revision": LONGBENCH_CODE_REVISION,
        "mode": mode,
        "context": context,
        "expected": len(expected),
        "responses": len(response_rows),
        "metrics": len(metric_rows),
        "missing": len(expected - set(responses)),
        "output_cap_failures": cap_failures,
        "errors": errors,
        "partial_accuracy": correct / len(response_rows) if response_rows else None,
        "official_accuracy": correct / len(expected) if complete and not errors else None,
        "complete": complete,
        "truncated_inputs": sum(row.get("truncated", False) for row in metric_rows),
        "median_request_seconds": statistics.median(latencies) if latencies else None,
        "median_decode_tok_s": statistics.median(rates) if rates else None,
        "by_group": by_group,
    }
    print(json.dumps(summary, indent=2))
    return summary


def validate(data_dir, tokenizer_path):
    from tokenizers import Tokenizer

    dataset_path = Path(data_dir) / "data.json"
    tokenizer_path = Path(tokenizer_path)
    if sha256(dataset_path) != DATASET_SHA256:
        raise RuntimeError("pinned LongBench v2 dataset hash mismatch")
    if sha256(tokenizer_path) != TOKENIZER_SHA256:
        raise RuntimeError("pinned Qwen tokenizer hash mismatch")
    rows = load_json(dataset_path)
    if len(rows) != EXPECTED_ROWS or len({row["_id"] for row in rows}) != EXPECTED_ROWS:
        raise RuntimeError(f"unexpected LongBench v2 dataset shape: {len(rows)} rows")
    tokenizer = Tokenizer.from_file(str(tokenizer_path)).compile()
    max_context = max(
        len(encode_ids(tokenizer, format_prompt(NO_COT_TEMPLATE, row))) for row in rows
    )
    print(json.dumps({
        "dataset_revision": DATASET_REVISION,
        "dataset_sha256": DATASET_SHA256,
        "rows": len(rows),
        "tokenizer_revision": TOKENIZER_REVISION,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "max_prompt_tokens_before_truncation": max_context,
        "length_counts": {
            key: sum(row["length"] == key for row in rows)
            for key in ("short", "medium", "long")
        },
    }, indent=2))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "validate", "run", "score"))
    parser.add_argument("--mode", choices=tuple(ANSWER_MAX_TOKENS), default="no-thinking")
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--data-dir", default="benchmarks/results/longbench-v2-20261224/data")
    parser.add_argument("--tokenizer", default="benchmarks/results/longbench-v2-20261224/tokenizer.json")
    parser.add_argument("--results-dir", default="benchmarks/results")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data_dir, args.tokenizer)
    elif args.command == "validate":
        validate(args.data_dir, args.tokenizer)
    elif args.command == "run":
        run(args.data_dir, args.tokenizer, args.results_dir, args.mode, args.context)
    else:
        score(args.data_dir, args.results_dir, args.mode, args.context)


if __name__ == "__main__":
    main()
