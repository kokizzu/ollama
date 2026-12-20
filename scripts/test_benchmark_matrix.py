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
            self.assertIn("| fork-automatic | coding | — | — | — | — | — | 0/3 | 0/3 |", report)
            self.assertIn("| fork-automatic | not measured |", report)
            self.assertIn("workload failed (1): HTTPError: HTTP Error 500: Internal Server Error", report)
            self.assertIn("## qwen3.5:4b-mtp-q4_K_M", report)
            self.assertIn("no session data", report)
