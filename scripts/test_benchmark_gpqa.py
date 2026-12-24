import csv
import importlib.util
import random
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("benchmark_gpqa.py")
SPEC = importlib.util.spec_from_file_location("benchmark_gpqa", SCRIPT)
GPQA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GPQA)


def sample_rows(count=3):
    return [
        {
            "Question": f"Synthetic question {index}?",
            "Correct Answer": f"correct-{index}",
            "Incorrect Answer 1": f"wrong-{index}-1",
            "Incorrect Answer 2": f"wrong-{index}-2",
            "Incorrect Answer 3": f"wrong-{index}-3",
            "Subdomain": f"synthetic-{index}",
        }
        for index in range(count)
    ]


class GPQATests(unittest.TestCase):
    def test_default_repeat_count_matches_pinned_simple_evals(self):
        self.assertEqual(GPQA.DEFAULT_REPEATS, 4)

    def test_prompt_matches_simple_evals_multichoice_format(self):
        prompt = GPQA.format_question(
            sample_rows(1)[0], ["A choice", "B choice", "C choice", "D choice"]
        )
        self.assertEqual(
            prompt,
            "Answer the following multiple choice question. The last line of your "
            "response should be of the following format: 'Answer: $LETTER' (without "
            "quotes) where LETTER is one of ABCD. Think step by step before answering.\n\n"
            "Synthetic question 0?\n\nA) A choice\nB) B choice\nC) C choice\nD) D choice",
        )

    def test_example_order_and_permutations_are_deterministic(self):
        rows = sample_rows()
        first = GPQA.build_examples(rows, repeats=2)
        second = GPQA.build_examples(rows, repeats=2)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 6)
        for repeat in range(2):
            self.assertEqual(
                {item["question_index"] for item in first if item["repeat"] == repeat},
                {0, 1, 2},
            )
            for item in (item for item in first if item["repeat"] == repeat):
                self.assertEqual(sorted(item["permutation"]), [0, 1, 2, 3])
                self.assertEqual(item["choices"][ord(item["gold"]) - ord("A")],
                                 rows[item["question_index"]]["Correct Answer"])

    def test_limited_examples_follow_simple_evals_seeded_sample(self):
        rows = sample_rows(8)
        rng = random.Random(0)
        expected_indexes = rng.sample(range(8), 3)
        examples = GPQA.build_examples(rows, repeats=1, limit=3)
        self.assertEqual([row["question_index"] for row in examples], expected_indexes)
        with self.assertRaises(ValueError):
            GPQA.build_examples(rows, repeats=2, limit=3)

    def test_answer_extraction_matches_official_first_answer_pattern(self):
        self.assertEqual(GPQA.extract_answer("Reasoning.\nAnswer: $c$"), "C")
        self.assertEqual(GPQA.extract_answer("Answer: A\nAnswer: D"), "A")
        self.assertIsNone(GPQA.extract_answer("I choose B"))
        self.assertIsNone(GPQA.extract_answer("Answer: (B)"))

    def test_csv_loader_checks_required_columns_and_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "gpqa_diamond.csv"
            rows = sample_rows(198)
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            loaded = GPQA.load_csv(path, "diamond")
            self.assertEqual(len(loaded), 198)

    def test_output_cap_counts_wrong_even_with_matching_answer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir = root / "data"
            data_dir.mkdir()
            data_path = data_dir / "gpqa_diamond.csv"
            rows = sample_rows(198)
            with data_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

            example = GPQA.build_examples(rows, repeats=1, limit=1)[0]
            responses_path, metrics_path, _ = GPQA.output_paths(
                root / "results", "diamond", 1, 8192, 1
            )
            GPQA.write_row(responses_path, {
                "key": example["key"],
                "gold": example["gold"],
                "pred": example["gold"],
                "error": None,
            })
            GPQA.write_row(metrics_path, {
                "key": example["key"],
                "output_cap": True,
                "error": None,
            })

            summary = GPQA.score(data_dir, root / "results", "diamond", 1, 1, 8192)
            self.assertEqual(summary["correct"], 0)
            self.assertEqual(summary["partial_accuracy"], 0.0)
            self.assertEqual(summary["output_cap_failures"], 1)


if __name__ == "__main__":
    unittest.main()
