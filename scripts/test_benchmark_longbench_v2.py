from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest

from benchmark_longbench_v2 import (
    answer_is_correct,
    COT_ANSWER_TEMPLATE,
    COT_TEMPLATE,
    extract_answer,
    format_prompt,
    read_jsonl,
    reconcile_checkpoints,
    truncate_prompt,
    write_row,
)


class CharacterTokenizer:
    def encode(self, text):
        return SimpleNamespace(ids=list(text))

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(tokens)


class LongBenchV2Tests(unittest.TestCase):
    def test_prompt_uses_official_placeholders(self):
        item = {
            "context": "report text",
            "question": "which option?",
            "choice_A": "first",
            "choice_B": "second",
            "choice_C": "third",
            "choice_D": "fourth",
        }

        prompt = format_prompt("$DOC$|$Q$|$C_A$|$C_B$|$C_C$|$C_D$", item)

        self.assertEqual(prompt, "report text|which option?|first|second|third|fourth")

    def test_cot_protocol_has_two_official_prompt_stages(self):
        item = {
            "context": "report text",
            "question": "which option?",
            "choice_A": "first",
            "choice_B": "second",
            "choice_C": "third",
            "choice_D": "fourth",
            "cot": "The third option matches.",
        }

        first = format_prompt(COT_TEMPLATE, item)
        final = format_prompt(COT_ANSWER_TEMPLATE, item)

        self.assertIn("Let’s think step by step:", first)
        self.assertIn("The text is too long and omitted here.", final)
        self.assertIn("The third option matches.", final)
        self.assertIn("Format your response as follows:", final)

    def test_head_tail_truncation_preserves_both_ends(self):
        prompt, original_tokens, kept_tokens, truncated = truncate_prompt(
            CharacterTokenizer(), "abcdefghij", 6
        )

        self.assertEqual(prompt, "abchij")
        self.assertEqual((original_tokens, kept_tokens, truncated), (10, 6, True))

    def test_answer_extraction_matches_official_format(self):
        self.assertEqual(extract_answer("The correct answer is (C)"), "C")
        self.assertEqual(extract_answer("The correct answer is B"), "B")
        self.assertIsNone(extract_answer("My choice is D"))

    def test_capped_answer_is_incorrect(self):
        self.assertFalse(answer_is_correct("C", "C", "length"))
        self.assertTrue(answer_is_correct("C", "C", "stop"))
        self.assertFalse(answer_is_correct("C", "C", None))
        self.assertFalse(answer_is_correct("C", "C", "stop", "length"))
        self.assertTrue(answer_is_correct("C", "C", "stop", "stop"))

    def test_resume_discards_orphaned_checkpoint_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            responses = Path(directory) / "responses.jsonl"
            metrics = Path(directory) / "metrics.jsonl"
            write_row(responses, {"_id": "complete"})
            write_row(responses, {"_id": "orphan-response"})
            write_row(metrics, {"_id": "complete"})
            write_row(metrics, {"_id": "orphan-metric"})

            completed = reconcile_checkpoints(responses, metrics)

            self.assertEqual(completed, {"complete"})
            self.assertEqual([row["_id"] for row in read_jsonl(responses)], ["complete"])
            self.assertEqual([row["_id"] for row in read_jsonl(metrics)], ["complete"])


if __name__ == "__main__":
    unittest.main()
