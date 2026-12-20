import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import manage_model_store


class Sha256FileTests(unittest.TestCase):
    def test_hashes_content_across_multiple_chunks(self):
        data = b"partial-model-data" * (512 * 1024)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial"
            path.write_bytes(data)

            self.assertEqual(manage_model_store.sha256_file(path), hashlib.sha256(data).hexdigest())


class PartialQuarantineTests(unittest.TestCase):
    def create_plan_inputs(self, root):
        model_store = root / "models"
        blobs = model_store / "blobs"
        blobs.mkdir(parents=True)
        expected_digest = hashlib.sha256(b"complete model layer").hexdigest()
        partial = blobs / f"sha256-{expected_digest}-partial"
        worker = blobs / f"{partial.name}-0"
        partial.write_bytes(b"corrupt partial layer")
        worker.write_bytes(b"worker state")

        plan_path = root / "partial-plan.json"
        quarantine_root = root / "quarantine"
        environment = {
            "OLLAMA_PARTIAL_DIGESTS": f"sha256:{expected_digest}",
            "OLLAMA_PARTIAL_PLAN": str(plan_path),
            "OLLAMA_PARTIAL_QUARANTINE_ROOT": str(quarantine_root),
        }
        return model_store, partial, worker, plan_path, quarantine_root, environment

    def test_plan_quarantine_and_rollback_use_exact_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_store, partial, worker, plan_path, quarantine_root, environment = self.create_plan_inputs(root)
            with patch.object(manage_model_store, "MODEL_STORE", model_store), patch.dict(os.environ, environment):
                manage_model_store.plan_partials()
                self.assertTrue(partial.is_file())
                self.assertTrue(worker.is_file())
                self.assertFalse(quarantine_root.exists())
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                self.assertEqual({Path(entry["source"]) for entry in plan["files"]}, {partial, worker})

                manage_model_store.quarantine_partials()
                self.assertFalse(partial.exists())
                self.assertFalse(worker.exists())
                self.assertEqual(plan_path.exists(), True)

                manage_model_store.rollback_partials()
                self.assertEqual(partial.read_bytes(), b"corrupt partial layer")
                self.assertEqual(worker.read_bytes(), b"worker state")
                self.assertFalse(quarantine_root.exists())

    def test_plan_rejects_partial_changed_after_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_store, partial, _, _, quarantine_root, environment = self.create_plan_inputs(root)
            with patch.object(manage_model_store, "MODEL_STORE", model_store), patch.dict(os.environ, environment):
                manage_model_store.plan_partials()
                partial.write_bytes(b"changed after planning")

                with self.assertRaisesRegex(RuntimeError, "changed since planning"):
                    manage_model_store.quarantine_partials()

                self.assertTrue(partial.is_file())
                self.assertFalse(quarantine_root.exists())

    def test_plan_resumes_after_interrupted_move(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_store, partial, worker, plan_path, quarantine_root, environment = self.create_plan_inputs(root)
            with patch.object(manage_model_store, "MODEL_STORE", model_store), patch.dict(os.environ, environment):
                manage_model_store.plan_partials()
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                quarantine_root.mkdir()
                first = plan["files"][0]
                os.replace(first["source"], first["destination"])
                plan["state"] = "quarantining"
                manage_model_store.write_json_atomic(plan_path, plan)

                manage_model_store.quarantine_partials()
                self.assertFalse(partial.exists())
                self.assertFalse(worker.exists())
                self.assertEqual(len(list(quarantine_root.iterdir())), 2)
