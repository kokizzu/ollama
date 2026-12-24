#!/usr/bin/env python3
"""Run the official MMLU-Pro API protocol against the local benchmark server."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
from urllib import error, request


DATASET_REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
EVALUATOR_REVISION = "f418b116db00b065c2aea046518d8fcf74d39872"
MODEL = "qwen3.5-2b-q4-k-m"
EXPECTED_TEST_ROWS = 12032
EXPECTED_VALIDATION_ROWS = 70
CONTEXT = 8192
MAX_TOKENS = 32768
TEMPERATURE = 0.1
TOP_P = 0.95
PROMPT_DELAY_S = 2.0
PATTERNS = (
    r"answer is \(?([A-J])\)?",
    r"[aA]nswer:\s*([A-J])",
    r"\b[A-J]\b",
)
BENCH_FILE = Path("/home/kyz/.local/state/codex/benchmarks/rs-20261224/bench.py")


def load_parquet(path):
    import pyarrow.parquet as parquet

    return parquet.read_table(path).to_pylist()


def preprocess(rows):
    grouped = {}
    for row in rows:
        row = dict(row)
        row["options"] = [option for option in row["options"] if option != "N/A"]
        grouped.setdefault(row["category"], []).append(row)
    return grouped


def load_data(data_dir):
    data_dir = Path(data_dir)
    tests = preprocess(load_parquet(data_dir / "test.parquet"))
    validation = preprocess(load_parquet(data_dir / "validation.parquet"))
    test_rows = [row for group in tests.values() for row in group]
    validation_rows = [row for group in validation.values() for row in group]
    if len(test_rows) != EXPECTED_TEST_ROWS or len(validation_rows) != EXPECTED_VALIDATION_ROWS:
        raise RuntimeError(
            f"Unexpected MMLU-Pro shape: test={len(test_rows)}, validation={len(validation_rows)}"
        )
    categories = sorted(tests)
    if categories != sorted(validation) or len(categories) != 14:
        raise RuntimeError("Unexpected MMLU-Pro category set")
    if any(len(validation[category]) != 5 for category in categories):
        raise RuntimeError("Expected five official validation demonstrations per subject")
    keys = {(row["category"], int(row["question_id"])) for row in test_rows}
    if len(keys) != EXPECTED_TEST_ROWS:
        raise RuntimeError("MMLU-Pro question IDs are not unique within their subjects")
    return tests, validation


def format_example(question, options, cot_content=""):
    if not cot_content:
        cot_content = "Let's think step by step."
    if cot_content.startswith("A: "):
        cot_content = cot_content[3:]
    example = f"Question: {question}\nOptions: "
    for index, option in enumerate(options):
        example += f"{'ABCDEFGHIJ'[index]}. {option}\n"
    if cot_content:
        example += f"Answer: {cot_content}\n\n"
    else:
        example += "Answer: "
    return example


def build_prompt(row, validation):
    category = row["category"]
    prompt = (
        f"The following are multiple choice questions (with answers) about {category}. "
        "Think step by step and then output the answer in the format of "
        '"The answer is (X)" at the end.\n\n'
    )
    for example in validation[category]:
        prompt += format_example(example["question"], example["options"], example["cot_content"])
    return prompt + format_example(row["question"], row["options"])


def extract_answer(text):
    for pattern in PATTERNS:
        matches = re.findall(pattern, text)
        if matches:
            return matches[-1]
    return None


def question_key(row):
    return row["category"], int(row["question_id"])


def answer_is_correct(answer, metric):
    return bool(
        answer
        and metric
        and not answer.get("error")
        and not metric.get("error")
        and metric.get("finish_reason") != "length"
        and answer.get("pred") == answer.get("answer")
    )


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows


def write_row(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def request_completion(url, api_model, prompt):
    body = {
        "model": api_model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": prompt}],
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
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
                first = first or time.monotonic()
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
        "finish_reason": finish,
    }


def output_paths(results_dir, mode, context=CONTEXT):
    results_dir = Path(results_dir)
    stem = f"rx6600xt-20261224-mmlu-pro-{mode}-ctx{context}"
    return (
        results_dir / f"{stem}-responses.jsonl",
        results_dir / f"{stem}-metrics.jsonl",
        results_dir / f"{stem}-server.jsonl",
    )


def prepare(data_dir):
    tests, validation = load_data(data_dir)
    counts = {category: len(rows) for category, rows in tests.items()}
    val_counts = {category: len(rows) for category, rows in validation.items()}
    first = next(iter(tests.values()))[0]
    prompt = build_prompt(first, validation)
    print(json.dumps({
        "dataset_revision": DATASET_REVISION,
        "evaluator_revision": EVALUATOR_REVISION,
        "test_rows": sum(counts.values()),
        "validation_rows": sum(val_counts.values()),
        "test_by_category": counts,
        "validation_by_category": val_counts,
        "first_prompt_chars": len(prompt),
        "first_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "sampling": {"temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": MAX_TOKENS},
        "context": CONTEXT,
        "official_minimum_request_pacing_s": PROMPT_DELAY_S,
    }, indent=2))


def load_bench():
    spec = importlib.util.spec_from_file_location("rs_bench", BENCH_FILE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load local benchmark helper: {BENCH_FILE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run(data_dir, results_dir, mode, context=CONTEXT):
    tests, validation = load_data(data_dir)
    rows = [row for group in tests.values() for row in group]
    response_path, metrics_path, server_path = output_paths(results_dir, mode, context)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    complete = read_jsonl(response_path)
    done = {(row["category"], int(row["question_id"])) for row in complete}
    todo = [row for row in rows if question_key(row) not in done]
    thinking = mode == "thinking"
    print(
        f"MMLU-Pro mode={mode}: test={len(rows)}, "
        f"already_complete={len(rows)-len(todo)}, remaining={len(todo)}",
        flush=True,
    )
    if not todo:
        return score(data_dir, results_dir, mode, context)

    bench = load_bench()
    bench.headroom(MODEL, context)
    server = bench.start_server(MODEL, context, thinking, False)
    proc, log_file, thread, stop, peak, url, api_model, startup_s, log_path = server
    print(f"server_ready model={api_model} startup_s={startup_s:.2f} log={log_path}", flush=True)
    begun = time.monotonic()
    last_start = None
    fatal_server_exit = False
    try:
        for index, row in enumerate(todo, 1):
            if last_start is not None:
                delay = PROMPT_DELAY_S - (time.monotonic() - last_start)
                if delay > 0:
                    time.sleep(delay)
            last_start = time.monotonic()
            prompt = build_prompt(row, validation)
            digest = hashlib.sha256(prompt.encode()).hexdigest()
            question_started = time.monotonic()
            try:
                result = request_completion(url, api_model, prompt)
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
                    "total_s": time.monotonic() - question_started,
                    "finish_reason": "error",
                }
                pred = None
                failure = f"{type(exc).__name__}: {exc}"
                fatal_server_exit = proc.poll() is not None
            write_row(response_path, {
                "question_id": int(row["question_id"]),
                "category": row["category"],
                "answer": row["answer"],
                "pred": pred,
                "model_outputs": result["response"],
                "error": failure,
            })
            write_row(metrics_path, {
                "question_id": int(row["question_id"]),
                "category": row["category"],
                "prompt_sha256": digest,
                "sampling": {"temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": MAX_TOKENS},
                "context": context,
                "mode": mode,
                "task_seconds": time.monotonic() - question_started,
                "correct": pred == row["answer"],
                "error": failure,
                **result,
            })
            if index == 1 or index % 25 == 0 or index == len(todo):
                print(
                    f"progress {index}/{len(todo)} elapsed_s={time.monotonic()-begun:.1f} "
                    f"subject={row['category']} id={row['question_id']} "
                    f"pred={pred} answer={row['answer']} tokens={result['completion_tokens']} "
                    f"error={failure}",
                    flush=True,
                )
            if fatal_server_exit:
                raise RuntimeError("Benchmark server exited after a request failure; inspect its log before resuming")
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


def score(data_dir, results_dir, mode, context=CONTEXT):
    tests, _ = load_data(data_dir)
    expected = {question_key(row) for group in tests.values() for row in group}
    response_path, metrics_path, _ = output_paths(results_dir, mode, context)
    answers = read_jsonl(response_path)
    metrics = read_jsonl(metrics_path)
    observed = {(row["category"], int(row["question_id"])) for row in answers}
    if len(observed) != len(answers):
        raise RuntimeError("Duplicate MMLU-Pro response keys")
    metric_map = {question_key(row): row for row in metrics}
    metric_keys = set(metric_map)
    if len(metric_keys) != len(metrics):
        raise RuntimeError("Duplicate MMLU-Pro metric keys")
    complete = observed == expected and metric_keys == expected
    by_category = {}
    for row in answers:
        subject = row["category"]
        metric = metric_map.get(question_key(row))
        entry = by_category.setdefault(subject, {"correct": 0, "total": 0, "errors": 0})
        entry["total"] += 1
        entry["correct"] += answer_is_correct(row, metric)
        entry["errors"] += row.get("error") is not None or (metric is None or metric.get("error") is not None)
    for entry in by_category.values():
        entry["accuracy"] = entry["correct"] / entry["total"] if entry["total"] else None
    result = {
        "mode": mode,
        "context": context,
        "dataset_revision": DATASET_REVISION,
        "evaluator_revision": EVALUATOR_REVISION,
        "expected": len(expected),
        "responses": len(answers),
        "missing": len(expected - observed),
        "extra": len(observed - expected),
        "correct": sum(answer_is_correct(row, metric_map.get(question_key(row))) for row in answers),
        "errors": sum(
            row.get("error") is not None
            or metric_map.get(question_key(row)) is None
            or metric_map[question_key(row)].get("error") is not None
            for row in answers
        ) + len(expected - observed),
        "output_cap_failures": sum(row.get("finish_reason") == "length" for row in metrics),
        "partial_accuracy": (
            sum(answer_is_correct(row, metric_map.get(question_key(row))) for row in answers) / len(answers)
            if answers else None
        ),
        "official_accuracy": (
            sum(answer_is_correct(row, metric_map.get(question_key(row))) for row in answers) / len(expected)
            if complete and expected else None
        ),
        "by_category": by_category,
        "metrics_rows": len(metrics),
        "median_request_seconds": statistics.median(row["total_s"] for row in metrics) if metrics else None,
        "complete": complete,
    }
    print(json.dumps(result, indent=2))
    return result


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "run", "score"))
    parser.add_argument("--mode", choices=("thinking", "no-thinking"), default="thinking")
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument(
        "--data-dir",
        default=os.environ.get(
            "MMLU_PRO_DATA_DIR",
            "/mnt/team512/discardable/public-benchmark-cache/mmlu-pro-20261224/data",
        ),
    )
    parser.add_argument("--results-dir", default="benchmarks/results")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data_dir)
    elif args.command == "run":
        run(args.data_dir, args.results_dir, args.mode, args.context)
    else:
        score(args.data_dir, args.results_dir, args.mode, args.context)


if __name__ == "__main__":
    main()
