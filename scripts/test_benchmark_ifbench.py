from pathlib import Path
import tempfile
import unittest

from benchmark_ifbench import output_paths, read_jsonl, response_is_scorable, score_prompt


class PassingVerifier:
    def __init__(self, instruction_id):
        self.instruction_id = instruction_id

    def build_description(self, *, marker):
        self.marker = marker

    def check_following(self, response):
        return self.marker in response


class FailingVerifier(PassingVerifier):
    def check_following(self, response):
        return False


class IFBenchScoringTests(unittest.TestCase):
    def test_prompt_passes_only_when_every_instruction_passes(self):
        item = {
            "instruction_id_list": ["first", "second"],
            "kwargs": [{"marker": "oak"}, {"marker": "pine"}],
        }
        registry = {"first": PassingVerifier, "second": PassingVerifier}

        result = score_prompt(item, "oak and pine", registry)

        self.assertTrue(result["prompt_pass"])
        self.assertEqual(result["instruction_passes"], [True, True])

    def test_prompt_fails_when_any_instruction_fails(self):
        item = {
            "instruction_id_list": ["first", "second"],
            "kwargs": [{"marker": "oak"}, {"marker": "pine"}],
        }
        registry = {"first": PassingVerifier, "second": FailingVerifier}

        result = score_prompt(item, "oak and pine", registry)

        self.assertFalse(result["prompt_pass"])
        self.assertEqual(result["instruction_passes"], [True, False])

    def test_rejects_misaligned_instruction_arguments(self):
        item = {"instruction_id_list": ["first", "second"], "kwargs": [{"marker": "oak"}]}

        with self.assertRaisesRegex(ValueError, "one kwargs object per instruction"):
            score_prompt(item, "oak", {"first": PassingVerifier, "second": PassingVerifier})

    def test_rejects_unknown_instruction(self):
        item = {"instruction_id_list": ["missing"], "kwargs": [{}]}

        with self.assertRaisesRegex(ValueError, "unknown instruction"):
            score_prompt(item, "anything", {})

    def test_context_is_part_of_result_paths(self):
        short_context = output_paths("/tmp/results", "thinking", 8192)
        long_context = output_paths("/tmp/results", "thinking", 32768)

        self.assertIn("ctx8192", str(short_context[0]))
        self.assertIn("ctx32768", str(long_context[0]))
        self.assertNotEqual(short_context[0], long_context[0])

    def test_missing_jsonl_is_empty_for_first_run(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            self.assertEqual(read_jsonl(Path(temp_dir) / "missing.jsonl"), [])

    def test_output_cap_failure_is_not_scorable(self):
        response = {"response": "oak", "error": None}
        metric = {"finish_reason": "length", "error": None}

        self.assertFalse(response_is_scorable(response, metric))

    def test_stopped_output_can_be_scored(self):
        response = {"response": "oak", "error": None}
        metric = {"finish_reason": "stop", "error": None}

        self.assertTrue(response_is_scorable(response, metric))


if __name__ == "__main__":
    unittest.main()
