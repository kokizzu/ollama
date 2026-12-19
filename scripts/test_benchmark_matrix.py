import io
import unittest
import urllib.error
from unittest.mock import patch

import benchmark_matrix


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
