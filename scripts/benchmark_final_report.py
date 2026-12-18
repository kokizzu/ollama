#!/usr/bin/env python3

"""Build the RX 6600 XT decision report from the recorded matrix JSONL files."""

from __future__ import annotations

import hashlib
import html
import json
import os
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MODEL_STORE = Path(os.environ.get("OLLAMA_BENCH_MODEL_STORE", "/mnt/team512/.ollama/models"))
WORKLOADS = ["coding", "json", "prose", "long_context"]
MODEL_INPUTS = [
    {
        "model": "qwen3:1.7b",
        "results": "benchmarks/results/rx6600xt-20261217T220912+0800.jsonl",
        "manifest": "manifests/registry.ollama.ai/library/qwen3/1.7b",
        "note": "Use only this model's rows from the primary matrix; the later qwen3:30b and qwen3.5 runs supersede its other model rows.",
    },
    {
        "model": "qwen3:30b",
        "results": "benchmarks/results/rx6600xt-20261218T035323+0800.jsonl",
        "manifest": "manifests/registry.ollama.ai/library/qwen3/30b",
        "note": "Corrected three-repeat run with think=true and 2,048-token coding, JSON, and prose limits.",
    },
    {
        "model": "qwen3.5:4b-mtp-q4_K_M",
        "results": "benchmarks/results/rx6600xt-20261218T064524+0800.jsonl",
        "manifest": "manifests/registry.ollama.ai/library/qwen3.5/4b-mtp-q4_K_M",
        "note": "Focused comparison of upstream, automatic Q8, isolated MTP-2, Q8, and Q8+MTP-2. The automatic Q8 row came from the transient candidate patch on fork commit e181cd46 and was removed after it failed the gates; `kv-q8_0` records the explicit Q8-only control.",
    },
]
PREFERRED_VARIANTS = [
    "upstream-default",
    "fork-automatic",
    "kv-q8_0",
    "fork-mtp-2",
    "kv-q8-mtp-2",
    "cpu-moe-all",
    "cpu-moe-first-half",
    "fit-target-512",
    "flash-forced-on",
    "flash-off",
    "combined",
]
OUTPUT_STEM = "rx6600xt-final-20261218"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def median(items: list[dict[str, Any]], field: str) -> float | None:
    values = [float(item[field]) for item in items if isinstance(item.get(field), (int, float))]
    return statistics.median(values) if values else None


def fmt(value: float | None, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if value is not None else "—"


def coverage(items: list[dict[str, Any]]) -> tuple[int, int]:
    return len(items), sum(item.get("correct") is True for item in items)


def variant_sort_key(variant: str) -> tuple[int, str]:
    try:
        return PREFERRED_VARIANTS.index(variant), variant
    except ValueError:
        return len(PREFERRED_VARIANTS), variant


def load_dataset(spec: dict[str, str]) -> dict[str, Any]:
    result_path = ROOT / spec["results"]
    if not result_path.is_file():
        raise RuntimeError(f"missing benchmark input: {result_path}")
    records = read_jsonl(result_path)
    metadata = next((row for row in records if row.get("record_type") == "metadata"), None)
    if metadata is None or int(metadata.get("repeats", 0)) != 3 or int(metadata.get("context_length", 0)) != 8192:
        raise RuntimeError(f"unexpected benchmark metadata in {result_path}")

    model = spec["model"]
    measurements = [
        row for row in records
        if row.get("record_type") == "measurement" and row.get("model") == model
    ]
    sessions = [
        row for row in records
        if row.get("record_type") == "session" and row.get("model") == model
    ]
    if not measurements or not sessions:
        raise RuntimeError(f"no measurements or sessions for {model} in {result_path}")

    manifest_path = MODEL_STORE / spec["manifest"]
    if not manifest_path.is_file():
        raise RuntimeError(f"missing model manifest: {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in measurements:
        grouped[(str(row["variant"]), str(row["workload"]))].append(row)
    session_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sessions:
        session_group[str(row["variant"])].append(row)

    variants = sorted({variant for variant, _ in grouped}, key=variant_sort_key)
    expected = int(metadata["repeats"])
    planned = len(variants) * len(WORKLOADS) * expected
    baseline = {
        workload: median(grouped.get(("upstream-default", workload), []), "generation_tokens_per_second")
        for workload in WORKLOADS
    }
    return {
        "spec": spec,
        "metadata": metadata,
        "result_path": result_path,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "manifest_layers": manifest.get("layers", []),
        "measurements": measurements,
        "sessions": sessions,
        "grouped": grouped,
        "session_group": session_group,
        "variants": variants,
        "expected_repeats": expected,
        "planned": planned,
        "measured": len(measurements),
        "baseline": baseline,
    }


def svg_heatmap(dataset: dict[str, Any], output_path: Path) -> None:
    variants = [variant for variant in dataset["variants"] if variant != "upstream-default"]
    left, top, cell_w, row_h = 210, 78, 150, 30
    width = left + len(WORKLOADS) * cell_w + 12
    height = top + max(1, len(variants)) * row_h + 32
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="10" y="26" font-size="17" font-weight="bold">{html.escape(dataset["spec"]["model"])}: generation change vs upstream</text>',
        '<text x="10" y="48" font-size="11" fill="#444">Median generation tok/s delta; gray means no valid upstream timing.</text>',
    ]
    for column, workload in enumerate(WORKLOADS):
        x = left + column * cell_w
        parts.append(f'<text x="{x + 4}" y="68" font-size="12">{html.escape(workload.replace("_", " "))}</text>')
    for row, variant in enumerate(variants):
        y = top + row * row_h
        parts.append(f'<text x="10" y="{y + 19}" font-size="12">{html.escape(variant)}</text>')
        for column, workload in enumerate(WORKLOADS):
            x = left + column * cell_w
            items = dataset["grouped"].get((variant, workload), [])
            value = median(items, "generation_tokens_per_second")
            base = dataset["baseline"].get(workload)
            measured, correct = coverage(items)
            if value is None or base is None or base == 0:
                label, color = "—", "#e5e7eb"
            else:
                delta = (value / base - 1.0) * 100
                label = f"{delta:+.1f}%"
                color = "#cce8d1" if delta >= 5 else "#e6f2e8" if delta > 0 else "#f8e5e5" if delta < -3 else "#f2eded"
            title = html.escape(f"{variant} / {workload}: {measured}/{dataset['expected_repeats']} measured, {correct}/{dataset['expected_repeats']} correct")
            parts.append(f'<g><title>{title}</title><rect x="{x}" y="{y}" width="142" height="24" rx="3" fill="{color}" stroke="#cbd5e1"/><text x="{x + 6}" y="{y + 16}" font-size="12">{label} ({correct}/{dataset["expected_repeats"]})</text></g>')
    parts.append('</svg>\n')
    output_path.write_text("".join(parts), encoding="utf-8")


def render_report(datasets: list[dict[str, Any]]) -> Path:
    results_dir = ROOT / "benchmarks" / "results"
    report_path = results_dir / f"{OUTPUT_STEM}.md"
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [
        "# RX 6600 XT Ollama optimization report",
        "",
        f"Generated: `{stamp}`",
        "",
        "Machine: Ryzen 9 5950X, Radeon RX 6600 XT 8 GB (gfx1032), 128 GB RAM, Pop!_OS 22.04. Backend: Vulkan/RADV. The frozen baseline is upstream `1abe35e6e6e777e858bbfbba283667ee8d516801`; all runs use llama.cpp `b11232`, 8K context, three alternating repeats, and the same local model tag for the paired baseline and fork processes.",
        "",
        "## Model identity and coverage",
        "",
        "| Model | Manifest SHA-256 | Workload rows | Planned | Sessions | Source JSONL |",
        "|---|---|---:|---:|---:|---|",
    ]
    for dataset in datasets:
        spec = dataset["spec"]
        lines.append(
            f"| {spec['model']} | `{dataset['manifest_sha256']}` | {dataset['measured']} | {dataset['planned']} | {len(dataset['sessions'])} | `{spec['results']}` |"
        )
    lines.extend([
        "",
        "The report uses only qwen3:1.7b rows from the initial full matrix. Its qwen3:30b rows used incorrect thinking/output settings and its qwen3.5 rows did not detect the MTP sidecar; both are superseded by the corrected, model-specific result files listed above. Each manifest hash anchors the model identity; all paired runs used the same local tag and model store.",
        "",
        "## Upstream baseline vs fork automatic path",
        "",
        "Generation change is `(fork / upstream - 1) × 100`. Missing rows have no fabricated timing. `Correct` is measured against the planned three repeats.",
        "",
        "| Model | Workload | Upstream gen tok/s | Fork auto gen tok/s | Δ gen | Fork measured | Fork correct |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for dataset in datasets:
        model = dataset["spec"]["model"]
        for workload in WORKLOADS:
            baseline_items = dataset["grouped"].get(("upstream-default", workload), [])
            automatic_items = dataset["grouped"].get(("fork-automatic", workload), [])
            base = median(baseline_items, "generation_tokens_per_second")
            auto = median(automatic_items, "generation_tokens_per_second")
            delta = f"{(auto / base - 1) * 100:+.1f}%" if auto is not None and base else "—"
            measured, correct = coverage(automatic_items)
            lines.append(f"| {model} | {workload} | {fmt(base)} | {fmt(auto)} | {delta} | {measured}/{dataset['expected_repeats']} | {correct}/{dataset['expected_repeats']} |")

    for dataset in datasets:
        model = dataset["spec"]["model"]
        spec = dataset["spec"]
        chart_name = f"{OUTPUT_STEM}-{model.replace(':', '-').replace('.', '-')}.svg"
        chart_path = results_dir / chart_name
        svg_heatmap(dataset, chart_path)
        lines.extend([
            "",
            f"## {model}",
            "",
            f"{spec['note']} Source run started `{dataset['metadata'].get('started_at', 'unknown')}` UTC. {dataset['measured']}/{dataset['planned']} workload rows were recorded.",
            "",
            f"![Generation tok/s change by workload for {model}]({chart_name})",
            "",
            "| Variant | Workload | Gen tok/s | Δ gen | Prefill tok/s | TTFT s | Total s | Measured | Correct |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for variant in dataset["variants"]:
            for workload in WORKLOADS:
                items = dataset["grouped"].get((variant, workload), [])
                gen = median(items, "generation_tokens_per_second")
                base = dataset["baseline"].get(workload)
                delta = f"{(gen / base - 1) * 100:+.1f}%" if gen is not None and base else "—"
                prefill = median(items, "prefill_tokens_per_second")
                ttft = median(items, "first_token_seconds")
                total = median(items, "total_duration_seconds")
                measured, correct = coverage(items)
                lines.append(
                    f"| {variant} | {workload} | {fmt(gen)} | {delta} | {fmt(prefill)} | {fmt(ttft)} | {fmt(total)} | {measured}/{dataset['expected_repeats']} | {correct}/{dataset['expected_repeats']} |"
                )

        lines.extend([
            "",
            "Cold and warm timings below follow the harness's fresh-process definition. A cold sample is the first request to a fresh Ollama process and includes model loading; later requests in that process are warm. `Cold load s` is the API-reported load duration.",
            "",
            "| Variant | Workload | Cold gen tok/s | Warm gen tok/s | Cold load s | Cold TTFT s | Warm TTFT s | Cold total s | Warm total s | Cold samples/correct | Warm samples/correct |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for variant in dataset["variants"]:
            for workload in WORKLOADS:
                items = dataset["grouped"].get((variant, workload), [])
                cold = [row for row in items if row.get("phase") == "cold_model_load"]
                warm = [row for row in items if row.get("phase") == "warm"]
                cold_correct = sum(row.get("correct") is True for row in cold)
                warm_correct = sum(row.get("correct") is True for row in warm)
                lines.append(
                    f"| {variant} | {workload} | {fmt(median(cold, 'generation_tokens_per_second'))} | {fmt(median(warm, 'generation_tokens_per_second'))} | {fmt(median(cold, 'load_duration_seconds'))} | {fmt(median(cold, 'first_token_seconds'))} | {fmt(median(warm, 'first_token_seconds'))} | {fmt(median(cold, 'total_duration_seconds'))} | {fmt(median(warm, 'total_duration_seconds'))} | {len(cold)}/{cold_correct} | {len(warm)}/{warm_correct} |"
                )

        lines.extend([
            "",
            "| Variant | Session failures | VRAM peak MiB | Runner PSS peak MiB | MemAvailable min MiB | Swap I/O MiB | Cache hit estimate | GPU/backend verification |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        for variant in dataset["variants"]:
            sessions = dataset["session_group"].get(variant, [])
            failures = sum(bool(row.get("workload_failure") or row.get("failure")) for row in sessions)
            vram = statistics.median([float(row["vram_peak_bytes"]) / (1024 * 1024) for row in sessions if isinstance(row.get("vram_peak_bytes"), (int, float))]) if any(isinstance(row.get("vram_peak_bytes"), (int, float)) for row in sessions) else None
            pss = statistics.median([float(row["runner_ram_pss_peak_bytes"]) / (1024 * 1024) for row in sessions if isinstance(row.get("runner_ram_pss_peak_bytes"), (int, float)) and float(row["runner_ram_pss_peak_bytes"]) >= 512 * 1024 * 1024]) if any(isinstance(row.get("runner_ram_pss_peak_bytes"), (int, float)) and float(row["runner_ram_pss_peak_bytes"]) >= 512 * 1024 * 1024 for row in sessions) else None
            available = statistics.median([float(row["system_mem_available_min_bytes"]) / (1024 * 1024) for row in sessions if isinstance(row.get("system_mem_available_min_bytes"), (int, float))]) if any(isinstance(row.get("system_mem_available_min_bytes"), (int, float)) for row in sessions) else None
            swap = statistics.median([float(row["swap_io_delta_bytes"]) / (1024 * 1024) for row in sessions if isinstance(row.get("swap_io_delta_bytes"), (int, float))]) if any(isinstance(row.get("swap_io_delta_bytes"), (int, float)) for row in sessions) else None
            cache = statistics.median([float(row["cache_hit_rate_estimate"]) * 100 for row in sessions if isinstance(row.get("cache_hit_rate_estimate"), (int, float))]) if any(isinstance(row.get("cache_hit_rate_estimate"), (int, float)) for row in sessions) else None
            states = sorted({str(row.get("gpu_verification", "unknown")) for row in sessions})
            lines.append(f"| {variant} | {failures}/{dataset['expected_repeats']} | {fmt(vram)} | {fmt(pss)} | {fmt(available)} | {fmt(swap)} | {fmt(cache, 1) + '%' if cache is not None else '—'} | {'; '.join(states)} |")

    lines.extend([
        "",
        "## Measurement limitations",
        "",
        "Runner RAM PSS below 512 MiB is suppressed because the early sampler did not include the native llama-server descendants. System MemAvailable and swap I/O remain separately reported. Cache-hit rate is an estimate from matching prompt-token counts; Ollama does not expose exact reused KV tokens.",
        "",
    ])
    for dataset in datasets:
        values = [
            float(row["runner_ram_pss_peak_bytes"]) / (1024 * 1024)
            for row in dataset["sessions"]
            if isinstance(row.get("runner_ram_pss_peak_bytes"), (int, float))
        ]
        if values and max(values) < 512:
            lines.append(
                f"- {dataset['spec']['model']}: sampled PSS was {min(values):.1f}–{max(values):.1f} MiB and is suppressed as an incomplete process-tree reading."
            )
        elif values:
            lines.append(
                f"- {dataset['spec']['model']}: sampled PSS ranged from {min(values):.1f} to {max(values):.1f} MiB across sessions."
            )
        else:
            lines.append(f"- {dataset['spec']['model']}: runner PSS was not recorded.")
    lines.extend([
        "",
        "## Decision",
        "",
        "No new optimization is enabled by default. The measured candidates failed the requested gates:",
        "",
        "- qwen3:1.7b Q8 KV and the combined setting missed the long-context retrieval marker in all three repeats. Other automatic-path changes stayed within about 2.1% of upstream and did not meet the 5% improvement threshold.",
        "- qwen3.5 automatic Q8 was 6.9–7.4% slower on coding, JSON, and prose; it also had missing timing rows. Q8+MTP-2 passed its own recorded checks but was 15.5% slower on prose, and no upstream long-context timing was available for comparison. Standalone f16 MTP-2 had repeated missing-timing failures.",
        "- qwen3:30b automatic behavior was within ±3% on JSON, long context, and prose, with +9.1% on coding; it did not add a new setting. CPU-MoE, Q8 KV, fit-target, Flash overrides, and combined variants were slower on at least one workload or failed correctness checks.",
        "- Flash Attention `auto` remains the existing default. Forced-on and off variants did not pass the cross-workload gates. ROCm was unavailable. Pinned llama.cpp `b11232` does not contain `--moe-cache-mib` or `--moe-cache-cpu-share`.",
        "- The embedded-MTP default change was removed because no requested benchmark model uses an embedded MTP head. Existing upstream defaults and explicit draft settings are preserved.",
        "",
        "All completed inference sessions verified Vulkan offload and GPU activity; the 30B corrected matrix offloaded all 49/49 layers, and the Qwen3.5 focused run offloaded 34/34. No OOM was recorded. Qwen3.5 stream failures are shown as missing measurements and are not assigned synthetic timings.",
        "",
        "## Reproduction",
        "",
        "```sh",
        "make -s bench-build-baseline",
        "make -s bench-build-fork-vulkan",
        "make -s bench-validate-matrix",
        "make -s bench-prepare-models",
        "make -s bench-run-hardware",
        "OLLAMA_BENCH_MODELS=qwen3:30b OLLAMA_BENCH_REPEATS=3 OLLAMA_BENCH_CONTEXT=8192 OLLAMA_BENCH_VARIANTS=upstream-default,fork-automatic,flash-forced-on,flash-off,kv-q8_0,fit-target-512,cpu-moe-all,cpu-moe-first-half,combined make -s bench-run-hardware",
        "OLLAMA_BENCH_MODELS=qwen3.5:4b-mtp-q4_K_M OLLAMA_BENCH_VARIANTS=upstream-default,kv-q8_0,fork-mtp-2,kv-q8-mtp-2,fork-automatic OLLAMA_BENCH_REPEATS=3 OLLAMA_BENCH_CONTEXT=8192 make -s bench-run-hardware",
        "make -s bench-final-report",
        "```",
        "",
        "The first default matrix includes qwen3:1.7b. Use the exact raw JSONL files listed above for the recorded measurements; `bench-final-report` regenerates this summary and the three heatmaps without rerunning inference.",
        "",
    ])
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def open_report() -> int:
    report_path = ROOT / "benchmarks" / "results" / f"{OUTPUT_STEM}.md"
    codium = shutil.which("codium")
    if not report_path.is_file():
        print(f"final benchmark report is missing: {report_path}", file=sys.stderr)
        return 1
    if not codium:
        print("VSCodium executable 'codium' was not found on PATH", file=sys.stderr)
        return 1
    subprocess.Popen(
        [codium, str(report_path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    print(f"Opened report in VSCodium: {report_path}")
    return 0


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "open":
        return open_report()
    if len(sys.argv) != 1:
        print(f"usage: {sys.argv[0]} [open]", file=sys.stderr)
        return 2
    try:
        datasets = [load_dataset(spec) for spec in MODEL_INPUTS]
        report_path = render_report(datasets)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"final benchmark report error: {error}", file=sys.stderr)
        return 1
    print(f"Report: {report_path}")
    for spec in MODEL_INPUTS:
        chart = ROOT / "benchmarks" / "results" / f"{OUTPUT_STEM}-{spec['model'].replace(':', '-').replace('.', '-')}.svg"
        print(f"Chart:  {chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
