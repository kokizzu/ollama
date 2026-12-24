import tempfile
import unittest
from pathlib import Path

from benchmark_checkpoint import apply, plan


class BenchmarkCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.results = self.root / "benchmarks" / "results"
        self.results.mkdir(parents=True)
        self.source = self.root / "active.jsonl"
        self.source.write_text('{"n":1}\n', encoding="utf-8")
        self.destination = self.results / "checkpoint.jsonl"

    def tearDown(self):
        self.temp.cleanup()

    def test_atomic_checkpoint_tracks_later_updates(self):
        details = plan(self.source, self.destination, self.results)
        self.assertFalse(details["destination_exists"])
        result = apply(self.source, self.destination, results_root=self.results)
        self.assertTrue(result["verified_atomic_copy"])
        self.assertEqual(self.source.read_bytes(), self.destination.read_bytes())

        with self.source.open("a", encoding="utf-8") as stream:
            stream.write('{"n":2}\n')
        updated = apply(self.source, self.destination, replace=True, results_root=self.results)
        self.assertEqual(updated["snapshot_records"], 2)
        self.assertEqual(self.source.read_bytes(), self.destination.read_bytes())

    def test_drops_incomplete_trailing_record(self):
        self.source.write_bytes(b'{"n":1}\n{"n":')
        result = apply(self.source, self.destination, results_root=self.results)
        self.assertEqual(result["snapshot_records"], 1)
        self.assertEqual(self.destination.read_bytes(), b'{"n":1}\n')

    def test_rejects_destination_outside_results(self):
        with self.assertRaises(ValueError):
            plan(self.source, self.root / "elsewhere.jsonl", self.results)

    def test_rejects_existing_destination_without_replace(self):
        self.destination.write_text("existing\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            apply(self.source, self.destination, results_root=self.results)


if __name__ == "__main__":
    unittest.main()
