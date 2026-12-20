import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import benchmark_matrix


class BenchmarkPathTests(unittest.TestCase):
    def test_build_root_defaults_to_checkout_and_accepts_explicit_path(self):
        checkout = Path("/tmp/ollama-checkout")
        self.assertEqual(
            benchmark_matrix.resolve_bench_root(checkout, None),
            checkout / "build" / "bench",
        )
        self.assertEqual(
            benchmark_matrix.resolve_bench_root(checkout, "/mnt/team512/ollama-bench"),
            Path("/mnt/team512/ollama-bench"),
        )

    def test_baseline_commit_comes_from_verified_source_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            bench_root = Path(directory)
            marker = bench_root / "upstream-baseline" / "source.commit"
            marker.parent.mkdir()
            marker.write_text("8a71c43b48a2f3adc89651b62d0ee95060f08cea\n", encoding="utf-8")
            self.assertEqual(
                benchmark_matrix.baseline_commit_for_build(bench_root),
                "8a71c43b48a2f3adc89651b62d0ee95060f08cea",
            )

    def test_performance_delta_sign_matches_good_direction(self):
        self.assertEqual(benchmark_matrix.delta_percent(105, 100, True), "+5.0%")
        self.assertEqual(benchmark_matrix.delta_percent(0.95, 1.0, False), "+5.3%")
        self.assertEqual(benchmark_matrix.delta_percent(105, 100, False), "-4.8%")


class RequestJSONTests(unittest.TestCase):
    def test_http_error_includes_response_body(self):
        body = b'{"error":"registry returned an upstream failure"}'
        error = urllib.error.HTTPError(
            "http://127.0.0.1:11434/api/pull",
            500,
            "Internal Server Error",
            None,
            io.BytesIO(body),
        )

        with patch("benchmark_matrix.urllib.request.urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "registry returned an upstream failure"):
                benchmark_matrix.request_json("http://127.0.0.1:11434/api/pull", {"name": "model"})


class RunRequestFailureTests(unittest.TestCase):
    server = SimpleNamespace(base_url="http://127.0.0.1:11434")
    spec = {"name": "prose", "prompt": "Say hello.", "num_predict": 8}
    variant = {"options": {}, "think": False}

    def test_generate_http_error_includes_response_body(self):
        error = urllib.error.HTTPError(
            "http://127.0.0.1:11434/api/generate",
            500,
            "Internal Server Error",
            None,
            io.BytesIO(b'{"error":"runner rejected model architecture"}'),
        )

        with patch("benchmark_matrix.urllib.request.urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "runner rejected model architecture"):
                benchmark_matrix.run_request(self.server, "example", self.spec, self.variant)

    def test_missing_final_metadata_describes_last_stream_item(self):
        stream = io.BytesIO(b'{"response":"partial","done":false}\n')

        with patch("benchmark_matrix.urllib.request.urlopen", return_value=stream):
            with self.assertRaisesRegex(
                RuntimeError,
                r"items=1, last_done=False, last_fields=done,response",
            ):
                benchmark_matrix.run_request(self.server, "example", self.spec, self.variant)


class ReportCoverageTests(unittest.TestCase):
    def test_optimization_gate_requires_repeatable_gain_and_no_large_regression(self):
        workloads = ("coding", "json", "long_context", "prose", "refusal_probe")
        records = []
        for repeat in range(1, 4):
            for workload in workloads:
                records.extend([
                    {
                        "record_type": "measurement",
                        "model": "toy",
                        "variant": "upstream-default",
                        "workload": workload,
                        "repeat": repeat,
                        "generation_tokens_per_second": 10,
                        "correct": True,
                    },
                    {
                        "record_type": "measurement",
                        "model": "toy",
                        "variant": "fit-target-512",
                        "workload": workload,
                        "repeat": repeat,
                        "generation_tokens_per_second": 10.6,
                        "correct": True,
                    },
                ])
            records.append({
                "record_type": "session",
                "model": "toy",
                "variant": "fit-target-512",
                "failure": None,
                "workload_failure": None,
                "gpu_verification": "Vulkan offload and GPU busy counter observed",
                "swap_io_delta_bytes": 1024 * 1024,
            })
        eligible = benchmark_matrix.optimization_gate_summary(records, 3)[0]
        self.assertTrue(eligible["eligible"])
        self.assertEqual(eligible["repeatable_gain_workloads"], ["coding", "json", "long_context", "prose"])

        for record in records:
            if record.get("record_type") == "measurement" and record.get("variant") == "fit-target-512" and record.get("workload") == "json":
                record["generation_tokens_per_second"] = 9.6
        rejected = benchmark_matrix.optimization_gate_summary(records, 3)[0]
        self.assertFalse(rejected["eligible"])
        self.assertIn("a core workload median regressed by more than 3%", rejected["reasons"])

    def test_merge_report_uses_paired_defaults_from_disjoint_sweeps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results_dir = root / "benchmarks" / "results"
            results_dir.mkdir(parents=True)
            common = {
                "baseline_commit": "a" * 40,
                "fork_commit": "b" * 40,
                "llama_cpp_version": "b13494",
                "repeats": 1,
                "context_length": 8192,
            }
            sweep_paths = []
            for model_name, candidate in (("toy-a", "flash-on"), ("toy-b", "kv-q8_0")):
                variants = ["upstream-default", "fork-automatic", candidate]
                run = [
                    {
                        "record_type": "metadata",
                        **dict(common, fork_commit="b" * 40 if model_name == "toy-a" else "c" * 40),
                        "models": [model_name],
                        "variants": variants,
                        "build_root": "/tmp/build",
                        "model_store": "/tmp/models",
                    },
                    {"record_type": "model", "model": model_name, "architecture": "toy", "generation_limits": {"coding": 8}},
                ]
                for variant in variants:
                    run.extend([
                        {
                            "record_type": "measurement",
                            "model": model_name,
                            "variant": variant,
                            "workload": "coding",
                            "trial_id": f"{model_name}-{variant}",
                            "repeat": 1,
                            "phase": "cold_model_load",
                            "generation_tokens_per_second": 12 if variant == candidate else 10,
                            "correct": True,
                        },
                        {"record_type": "session", "model": model_name, "variant": variant, "trial_id": f"{model_name}-{variant}"},
                    ])
                sweep_path = results_dir / f"{model_name}.jsonl"
                sweep_path.write_text("".join(json.dumps(record) + "\n" for record in run), encoding="utf-8")
                sweep_paths.append(sweep_path)
            output_path = results_dir / "combined.jsonl"

            with patch.object(benchmark_matrix, "ROOT", root):
                merged, report_path, chart_path = benchmark_matrix.merge_benchmark_results(
                    sweep_paths, output_path
                )

            records = [json.loads(line) for line in merged.read_text(encoding="utf-8").splitlines()]
            metadata = records[0]
            measurements = [record for record in records if record.get("record_type") == "measurement"]
            models = {record["model"]: record for record in records if record.get("record_type") == "model"}
            self.assertEqual(metadata["models"], ["toy-a", "toy-b"])
            self.assertEqual(metadata["fork_commits"], ["b" * 40, "c" * 40])
            self.assertEqual([run["fork_commit"] for run in metadata["source_runs"]], ["b" * 40, "c" * 40])
            self.assertEqual(metadata["variants"], ["upstream-default", "fork-automatic", "flash-on", "kv-q8_0"])
            self.assertEqual(models["toy-a"]["benchmark_variants"], ["upstream-default", "fork-automatic", "flash-on"])
            self.assertEqual(models["toy-b"]["benchmark_variants"], ["upstream-default", "fork-automatic", "kv-q8_0"])
            self.assertEqual(sum(record["variant"] == "upstream-default" for record in measurements), 2)
            self.assertEqual(sum(record["variant"] == "flash-on" for record in measurements), 1)
            self.assertTrue(report_path.is_file())
            self.assertTrue(chart_path.is_file())
            report = report_path.read_text(encoding="utf-8")
            self.assertIn("Cold gen tok/s", report)
            self.assertIn("Automatic-default gate", report)
            self.assertIn("Regenerate this combined JSONL", report)
            self.assertIn("Fork commits vary by source run", report)
            self.assertIn("`" + "c" * 40 + "`", report)
            self.assertIn("toy-a", report)

    def test_merge_report_rejects_different_context_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.jsonl"
            second = root / "second.jsonl"
            common = {
                "record_type": "metadata",
                "baseline_commit": "a" * 40,
                "fork_commit": "b" * 40,
                "llama_cpp_version": "b13494",
                "repeats": 3,
                "models": ["toy"],
                "variants": ["upstream-default", "fork-automatic"],
            }
            first.write_text(json.dumps(dict(common, context_length=8192)) + "\n", encoding="utf-8")
            second.write_text(json.dumps(dict(common, context_length=4096)) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "context_length"):
                benchmark_matrix.merge_benchmark_results([first, second], root / "combined.jsonl")

    def test_merge_report_rejects_overlapping_models_to_preserve_paired_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.jsonl"
            second = root / "second.jsonl"
            common = {
                "record_type": "metadata",
                "baseline_commit": "a" * 40,
                "fork_commit": "b" * 40,
                "llama_cpp_version": "b13494",
                "repeats": 3,
                "context_length": 8192,
                "models": ["toy"],
                "variants": ["upstream-default", "fork-automatic", "fit-target-512"],
            }
            for path, started_at in ((first, "first"), (second, "second")):
                record = dict(common, started_at=started_at)
                path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "overlapping model runs"):
                benchmark_matrix.merge_benchmark_results([first, second], root / "combined.jsonl")

    def test_report_lists_requested_model_without_measurements_and_its_failure(self):
        records = [
            {
                "record_type": "metadata",
                "models": ["qwen3.5:4b-mtp-q4_K_M", "mimo-v2.6:9b-q4_K_M"],
                "variants": ["upstream-default", "fork-automatic"],
                "repeats": 3,
                "context_length": 8192,
            },
            {
                "record_type": "model",
                "model": "mimo-v2.6:9b-q4_K_M",
                "architecture": "qwen35",
                "mtp_source": "none",
                "think_mode": False,
                "advertised_context_length": 262144,
                "generation_limits": {
                    "coding": 1024,
                    "json": 96,
                    "long_context": 512,
                    "prose": 128,
                    "refusal_probe": 256,
                },
            },
            {
                "record_type": "session",
                "model": "mimo-v2.6:9b-q4_K_M",
                "variant": "upstream-default",
                "workload_failure": "HTTPError: HTTP Error 500: Internal Server Error",
                "failure": "HTTPError: HTTP Error 500: Internal Server Error",
                "offloaded_layers": 28,
                "total_layers": 33,
                "gpu_verification": "Vulkan offload and GPU busy counter observed",
            },
            {
                "record_type": "session",
                "model": "mimo-v2.6:9b-q4_K_M",
                "variant": "fork-automatic",
                "workload_failure": "HTTPError: HTTP Error 500: Internal Server Error",
                "failure": "HTTPError: HTTP Error 500: Internal Server Error",
                "offloaded_layers": 28,
                "total_layers": 33,
                "gpu_verification": "Vulkan offload and GPU busy counter observed",
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results_path = root / "results.jsonl"
            report_path = root / "report.md"
            chart_path = root / "chart.svg"
            results_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )

            with patch.object(benchmark_matrix, "ROOT", root):
                benchmark_matrix.generate_report(results_path, report_path, chart_path)

            report = report_path.read_text(encoding="utf-8")
            self.assertIn("## mimo-v2.6:9b-q4_K_M", report)
            self.assertIn("| fork-automatic | coding | — | — | — | — | — | — | — | — | — | — | 0/3 | 0/3 |", report)
            self.assertIn("| fork-automatic | not measured |", report)
            self.assertIn("workload failed (1): HTTPError: HTTP Error 500: Internal Server Error", report)
            self.assertIn("## qwen3.5:4b-mtp-q4_K_M", report)
            self.assertIn("no session data", report)
