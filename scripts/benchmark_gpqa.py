#!/usr/bin/env python3
"""Run the pinned simple-evals GPQA protocol against the local OpenAI API."""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import statistics
import tempfile
import time
from urllib import error, request
import zipfile


GPQA_COMMIT = "56686c06f5e19865c153de0fdb11be3890014df7"
GPQA_ARCHIVE_SHA256 = "461ae7329f15a3e35f8184d2dac24b990f34fdf12f366ca4062d8e6638cd08dc"
GPQA_ARCHIVE_URL = (
    "https://github.com/idavidrein/gpqa/raw/"
    f"{GPQA_COMMIT}/dataset.zip"
)
SIMPLE_EVALS_COMMIT = "652c89d0ca9df547706735883097e9537d40dc47"
EXPECTED_ROWS = {"main": 448, "diamond": 198}
DEFAULT_REPEATS = 4
CSV_NAMES = {"main": "gpqa_main.csv", "diamond": "gpqa_diamond.csv"}
CSV_FIELDS = (
    "Question",
    "Correct Answer",
    "Incorrect Answer 1",
    "Incorrect Answer 2",
    "Incorrect Answer 3",
)
QUERY_TEMPLATE = """Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{Question}

A) {A}
B) {B}
C) {C}
D) {D}"""
ANSWER_PATTERN = re.compile(r"(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?")
SYSTEM_MESSAGE = "You are a helpful assistant."
TEMPERATURE = 0.5
MAX_TOKENS = 2048
MODEL_ID = "qwen3.5-2b-q4-k-m"
ARCHIVE_PASSWORD = b"deserted-untie-orchid"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_archive(archive_path):
    archive_path = Path(archive_path)
    archive_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=archive_path.parent, prefix=".gpqa-", delete=False
        ) as output:
            temporary = Path(output.name)
            with request.urlopen(GPQA_ARCHIVE_URL, timeout=120) as response:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
        if sha256(temporary) != GPQA_ARCHIVE_SHA256:
            raise RuntimeError("pinned GPQA archive SHA-256 mismatch")
        os.chmod(temporary, 0o600)
        temporary.replace(archive_path)
    except error.URLError as exc:
        raise RuntimeError(f"could not download the pinned GPQA archive: {exc}") from exc
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_csv(path, variant):
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or any(field not in reader.fieldnames for field in CSV_FIELDS):
            raise RuntimeError(f"unexpected GPQA {variant} CSV columns")
        for row in reader:
            if any(not (row.get(field) or "").strip() for field in CSV_FIELDS):
                raise RuntimeError(f"empty required field in GPQA {variant} CSV")
            rows.append(row)
    if len(rows) != EXPECTED_ROWS[variant]:
        raise RuntimeError(
            f"unexpected GPQA {variant} row count: {len(rows)}; "
            f"expected {EXPECTED_ROWS[variant]}"
        )
    return rows


def prepare(archive_path, data_dir):
    archive_path = Path(archive_path)
    if not archive_path.is_file():
        download_archive(archive_path)
    archive_hash = sha256(archive_path)
    if archive_hash != GPQA_ARCHIVE_SHA256:
        raise RuntimeError("pinned GPQA archive SHA-256 mismatch")

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    found = {}
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            name = PurePosixPath(member.filename)
            if member.is_dir() or name.name not in CSV_NAMES.values():
                continue
            if name.is_absolute() or ".." in name.parts:
                raise RuntimeError("unsafe path in pinned GPQA archive")
            if name.name in found:
                raise RuntimeError(f"duplicate {name.name} in pinned GPQA archive")
            found[name.name] = member
        if set(found) != set(CSV_NAMES.values()):
            raise RuntimeError("pinned GPQA archive is missing main or Diamond data")

        extracted = {}
        for variant, filename in CSV_NAMES.items():
            destination = data_dir / filename
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=data_dir, prefix=".gpqa-", delete=False
                ) as output:
                    temporary = Path(output.name)
                    with archive.open(found[filename], pwd=ARCHIVE_PASSWORD) as source:
                        while True:
                            chunk = source.read(1024 * 1024)
                            if not chunk:
                                break
                            output.write(chunk)
                os.chmod(temporary, 0o600)
                temporary.replace(destination)
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
            rows = load_csv(destination, variant)
            extracted[variant] = {
                "file": filename,
                "rows": len(rows),
                "sha256": sha256(destination),
            }

    manifest = {
        "dataset_commit": GPQA_COMMIT,
        "dataset_archive_sha256": archive_hash,
        "simple_evals_commit": SIMPLE_EVALS_COMMIT,
        "variants": extracted,
    }
    manifest_path = data_dir / "manifest.json"
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    temporary.replace(manifest_path)
    print(json.dumps(manifest, indent=2))
    return manifest


def validate(archive_path, data_dir):
    archive_path = Path(archive_path)
    data_dir = Path(data_dir)
    if not archive_path.is_file() or sha256(archive_path) != GPQA_ARCHIVE_SHA256:
        raise RuntimeError("pinned GPQA archive missing or hash mismatch; run prepare")
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("GPQA manifest missing; run prepare")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("dataset_commit") != GPQA_COMMIT
        or manifest.get("dataset_archive_sha256") != GPQA_ARCHIVE_SHA256
        or manifest.get("simple_evals_commit") != SIMPLE_EVALS_COMMIT
    ):
        raise RuntimeError("GPQA manifest source pin mismatch")
    checked = {}
    for variant, filename in CSV_NAMES.items():
        path = data_dir / filename
        rows = load_csv(path, variant)
        expected = manifest.get("variants", {}).get(variant, {})
        digest = sha256(path)
        if expected.get("file") != filename or expected.get("sha256") != digest:
            raise RuntimeError(f"GPQA {variant} CSV hash mismatch; run prepare")
        checked[variant] = {"rows": len(rows), "sha256": digest}
    result = {**manifest, "validated": checked}
    print(json.dumps(result, indent=2))
    return result


def build_examples(rows, repeats, limit=None):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if limit is not None and not 1 <= limit <= len(rows):
        raise ValueError("limit must be within the dataset size")
    if limit is not None and repeats != 1:
        raise ValueError("simple-evals supports limited examples with one repeat only")

    rng = random.Random(0)
    indexed_rows = list(enumerate(rows))
    if limit is not None:
        selected_indexes = rng.sample(range(len(indexed_rows)), limit)
        indexed_rows = [indexed_rows[index] for index in selected_indexes]

    examples = []
    total_rows = len(indexed_rows)
    for repeat in range(repeats):
        for question_index, row in indexed_rows:
            original_choices = [
                row["Correct Answer"],
                row["Incorrect Answer 1"],
                row["Incorrect Answer 2"],
                row["Incorrect Answer 3"],
            ]
            permutation = rng.sample(range(4), 4)
            choices = [original_choices[index] for index in permutation]
            gold = "ABCD"[choices.index(row["Correct Answer"])]
            examples.append({
                "key": f"q{question_index:04d}-r{repeat:02d}",
                "question_index": question_index,
                "repeat": repeat,
                "permutation": permutation,
                "choices": choices,
                "gold": gold,
                "subdomain": row.get("Subdomain") or row.get("Sub Domain") or None,
            })
    if len(examples) != total_rows * repeats:
        raise RuntimeError("incorrect GPQA example expansion")
    return examples


def format_question(row, choices):
    values = {
        "Question": row["Question"],
        "A": choices[0],
        "B": choices[1],
        "C": choices[2],
        "D": choices[3],
    }
    return QUERY_TEMPLATE.format(**values)


def extract_answer(response):
    match = ANSWER_PATTERN.search(response or "")
    return match.group(1).upper() if match else None


def write_row(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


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


def output_paths(results_dir, variant, repeats, context, limit):
    suffix = f"-sample{limit}" if limit is not None else ""
    stem = f"rx6600xt-20261224-gpqa-{variant}-r{repeats}-ctx{context}{suffix}"
    results_dir = Path(results_dir)
    return (
        results_dir / f"{stem}-responses.jsonl",
        results_dir / f"{stem}-metrics.jsonl",
        results_dir / f"{stem}-server.jsonl",
    )


def reconcile(responses_path, metrics_path):
    responses = read_jsonl(responses_path)
    metrics = read_jsonl(metrics_path)
    response_ids = [row["key"] for row in responses]
    metric_ids = [row["key"] for row in metrics]
    if len(response_ids) != len(set(response_ids)) or len(metric_ids) != len(set(metric_ids)):
        raise RuntimeError("duplicate GPQA response or metric keys")
    complete = set(response_ids) & set(metric_ids)
    if len(complete) != len(response_ids) or len(complete) != len(metric_ids):
        responses = [row for row in responses if row["key"] in complete]
        metrics = [row for row in metrics if row["key"] in complete]
        replace_jsonl(responses_path, responses)
        replace_jsonl(metrics_path, metrics)
    return complete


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


def load_bench(helper_path):
    helper_path = Path(helper_path)
    spec = importlib.util.spec_from_file_location("gpqa_rs_bench", helper_path)
    if not spec or not spec.loader:
        raise RuntimeError(f"could not load local benchmark helper: {helper_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def request_completion(url, model, prompt):
    body = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": prompt},
        ],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
    }
    req = request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    started = time.monotonic()
    visible = []
    first = None
    last = None
    usage = {}
    finish_reason = None
    try:
        response = request.urlopen(req, timeout=3600)
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail[:500]}") from exc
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
            finish_reason = choice.get("finish_reason") or finish_reason
            content = (choice.get("delta") or {}).get("content") or ""
            if content:
                now = time.monotonic()
                first = first or now
                last = now
                visible.append(content)
    ended = time.monotonic()
    completion_tokens = usage.get("completion_tokens")
    decode_s = last - first if first is not None and last is not None and last > first else None
    return {
        "response": "".join(visible),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": completion_tokens,
        "ttft_s": first - started if first is not None else None,
        "total_s": ended - started,
        "decode_s": decode_s,
        "decode_tok_s": completion_tokens / decode_s if completion_tokens and decode_s else None,
        "finish_reason": finish_reason,
    }


def run(archive_path, data_dir, results_dir, helper_path, variant, repeats, limit, context):
    if not helper_path:
        raise RuntimeError("GPQA run requires --bench-helper for local model profiling")
    validate(archive_path, data_dir)
    rows = load_csv(Path(data_dir) / CSV_NAMES[variant], variant)
    examples = build_examples(rows, repeats, limit)
    responses_path, metrics_path, server_path = output_paths(
        results_dir, variant, repeats, context, limit
    )
    completed = reconcile(responses_path, metrics_path)
    todo = [example for example in examples if example["key"] not in completed]
    print(
        f"GPQA {variant}: questions={len(rows)}, repeats={repeats}, "
        f"expected={len(examples)}, complete={len(completed)}, remaining={len(todo)}",
        flush=True,
    )
    if not todo:
        return score(data_dir, results_dir, variant, repeats, limit, context)

    bench = load_bench(helper_path)
    host = bench.headroom(MODEL_ID, context)
    server = bench.start_server(MODEL_ID, context, False, False)
    proc, log_file, thread, stop, peak, url, api_model, startup_s, log_path = server
    write_row(server_path, {
        "event": "start",
        "variant": variant,
        "repeats": repeats,
        "context": context,
        "limit": limit,
        "model": api_model,
        "startup_s": startup_s,
        "log": str(log_path),
        "host": host,
        "dataset_commit": GPQA_COMMIT,
        "simple_evals_commit": SIMPLE_EVALS_COMMIT,
    })
    started = time.monotonic()
    failure = None
    try:
        for index, example in enumerate(todo, 1):
            source_row = rows[example["question_index"]]
            prompt = format_question(source_row, example["choices"])
            try:
                result = request_completion(url, api_model, prompt)
                pred = extract_answer(result["response"])
                answer_error = None
            except Exception as exc:
                result = {
                    "response": "",
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "ttft_s": None,
                    "total_s": None,
                    "decode_s": None,
                    "decode_tok_s": None,
                    "finish_reason": None,
                }
                pred = None
                answer_error = f"{type(exc).__name__}: {exc}"
                failure = answer_error

            write_row(responses_path, {
                "key": example["key"],
                "question_index": example["question_index"],
                "repeat": example["repeat"],
                "permutation": example["permutation"],
                "gold": example["gold"],
                "pred": pred,
                "correct": pred == example["gold"],
                "response": result["response"],
                "error": answer_error,
            })
            write_row(metrics_path, {
                "key": example["key"],
                "subdomain": example["subdomain"],
                "variant": variant,
                "repeats": repeats,
                "context": context,
                "temperature": TEMPERATURE,
                "max_tokens": MAX_TOKENS,
                "system_message": SYSTEM_MESSAGE,
                "output_cap": result["finish_reason"] == "length",
                "correct": pred == example["gold"],
                "error": answer_error,
                **{key: value for key, value in result.items() if key != "response"},
            })
            if index == 1 or index % 25 == 0 or index == len(todo):
                print(
                    f"progress {len(completed)+index}/{len(examples)} "
                    f"elapsed_s={time.monotonic()-started:.1f} "
                    f"repeat={example['repeat']+1} index={example['question_index']} "
                    f"pred={pred} gold={example['gold']} "
                    f"tokens={result['completion_tokens']} "
                    f"finish={result['finish_reason']} error={answer_error}",
                    flush=True,
                )
            if answer_error:
                raise RuntimeError("GPQA request failed; preserved the failed sample and stopped")
    finally:
        status = bench.stop_server(proc, log_file, thread, stop, peak, log_path)
        write_row(server_path, {
            "event": "stop",
            "variant": variant,
            "repeats": repeats,
            "context": context,
            "elapsed_s": time.monotonic() - started,
            **status,
        })
    if failure:
        raise RuntimeError("GPQA stopped after a request error; inspect the saved row before resuming")
    return score(data_dir, results_dir, variant, repeats, limit, context)


def score(data_dir, results_dir, variant, repeats, limit, context):
    rows = load_csv(Path(data_dir) / CSV_NAMES[variant], variant)
    examples = build_examples(rows, repeats, limit)
    expected = {example["key"] for example in examples}
    responses_path, metrics_path, _ = output_paths(
        results_dir, variant, repeats, context, limit
    )
    response_rows = read_jsonl(responses_path)
    metric_rows = read_jsonl(metrics_path)
    responses = {row["key"]: row for row in response_rows}
    metrics = {row["key"]: row for row in metric_rows}
    if len(responses) != len(response_rows) or len(metrics) != len(metric_rows):
        raise RuntimeError("duplicate GPQA response or metric keys")
    complete = set(responses) == expected and set(metrics) == expected
    errors = sum(row.get("error") is not None for row in response_rows)
    scoreable = [
        (response, metrics[key])
        for key, response in responses.items()
        if key in metrics and not response.get("error")
    ]
    correct = sum(
        response.get("pred") == response.get("gold") and not metric.get("output_cap")
        for response, metric in scoreable
    )
    valid = len(scoreable)
    per_repeat = []
    for repeat in range(repeats):
        repeat_rows = [
            (responses.get(example["key"]), metrics.get(example["key"]))
            for example in examples
            if example["repeat"] == repeat
        ]
        answered = [
            (response, metric)
            for response, metric in repeat_rows
            if response and metric and not response.get("error")
        ]
        per_repeat.append({
            "repeat": repeat + 1,
            "correct": sum(
                response.get("pred") == response.get("gold") and not metric.get("output_cap")
                for response, metric in answered
            ),
            "total": len(answered),
            "expected": len(repeat_rows),
        })
    times = [row["total_s"] for row in metric_rows if row.get("total_s") is not None]
    ttft = [row["ttft_s"] for row in metric_rows if row.get("ttft_s") is not None]
    decode_rates = [row["decode_tok_s"] for row in metric_rows if row.get("decode_tok_s") is not None]
    output_caps = sum(bool(row.get("output_cap")) for row in metric_rows)
    summary = {
        "benchmark": "GPQA",
        "variant": variant,
        "dataset_commit": GPQA_COMMIT,
        "dataset_archive_sha256": GPQA_ARCHIVE_SHA256,
        "simple_evals_commit": SIMPLE_EVALS_COMMIT,
        "questions": len(rows),
        "repeats": repeats,
        "limit": limit,
        "expected_generations": len(expected),
        "responses": len(response_rows),
        "metrics": len(metric_rows),
        "missing": len(expected - set(responses)),
        "errors": errors,
        "output_cap_failures": output_caps,
        "correct": correct,
        "partial_accuracy": correct / valid if valid else None,
        "official_accuracy": (
            correct / len(expected)
            if complete and not errors and limit is None
            else None
        ),
        "complete": complete,
        "median_ttft_s": statistics.median(ttft) if ttft else None,
        "median_total_s": statistics.median(times) if times else None,
        "median_decode_tok_s": statistics.median(decode_rates) if decode_rates else None,
        "per_repeat": per_repeat,
    }
    print(json.dumps(summary, indent=2))
    return summary


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "validate", "run", "score"))
    parser.add_argument("--archive", default="benchmarks/results/gpqa-20261224/dataset.zip")
    parser.add_argument("--data-dir", default="benchmarks/results/gpqa-20261224/data")
    parser.add_argument("--results-dir", default="benchmarks/results")
    parser.add_argument(
        "--bench-helper",
    )
    parser.add_argument("--variant", choices=tuple(CSV_NAMES), default="diamond")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--context", type=int, default=8192)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.archive, args.data_dir)
    elif args.command == "validate":
        validate(args.archive, args.data_dir)
    elif args.command == "run":
        run(
            args.archive,
            args.data_dir,
            args.results_dir,
            args.bench_helper,
            args.variant,
            args.repeats,
            args.limit,
            args.context,
        )
    elif args.command == "score":
        score(
            args.data_dir,
            args.results_dir,
            args.variant,
            args.repeats,
            args.limit,
            args.context,
        )


if __name__ == "__main__":
    main()
