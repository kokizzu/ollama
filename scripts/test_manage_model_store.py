import hashlib
import tempfile
import unittest
from pathlib import Path

import manage_model_store


class Sha256FileTests(unittest.TestCase):
    def test_hashes_content_across_multiple_chunks(self):
        data = b"partial-model-data" * (512 * 1024)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial"
            path.write_bytes(data)

            self.assertEqual(manage_model_store.sha256_file(path), hashlib.sha256(data).hexdigest())
