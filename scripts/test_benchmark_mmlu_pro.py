import unittest

from benchmark_mmlu_pro import answer_is_correct, build_prompt, extract_answer, format_example, output_paths, question_key


class MMLUProPromptTests(unittest.TestCase):
    def test_format_example_matches_official_format(self):
        self.assertEqual(
            format_example("Q?", ["yes", "no"], "A: Because."),
            "Question: Q?\nOptions: A. yes\nB. no\nAnswer: Because.\n\n",
        )

    def test_build_prompt_uses_five_subject_demos(self):
        validation = {
            "math": [
                {"question": f"Demo {index}", "options": ["x", "y"], "cot_content": "A: proof"}
                for index in range(5)
            ]
        }
        row = {
            "category": "math",
            "question": "Target?",
            "options": ["one", "two"],
        }
        prompt = build_prompt(row, validation)
        self.assertEqual(prompt.count("Answer: proof"), 5)
        self.assertIn("The following are multiple choice questions (with answers) about math.", prompt)
        self.assertTrue(
            prompt.endswith(
                "Question: Target?\nOptions: A. one\nB. two\n"
                "Answer: Let's think step by step.\n\n"
            )
        )

    def test_answer_extraction_uses_official_patterns(self):
        self.assertEqual(extract_answer("The answer is (C)."), "C")
        self.assertEqual(extract_answer("Final Answer: E"), "E")
        self.assertEqual(extract_answer("reasoning mentions A, final is H"), "H")
        self.assertIsNone(extract_answer("No choice was produced"))

    def test_question_key_is_subject_scoped(self):
        first = {"category": "math", "question_id": 3}
        second = {"category": "physics", "question_id": 3}
        self.assertNotEqual(question_key(first), question_key(second))

    def test_context_is_part_of_result_paths(self):
        short_context = output_paths("/tmp/results", "no-thinking", 8192)
        long_context = output_paths("/tmp/results", "no-thinking", 32768)

        self.assertIn("ctx8192", str(short_context[0]))
        self.assertIn("ctx32768", str(long_context[0]))
        self.assertNotEqual(short_context[0], long_context[0])

    def test_output_cap_failure_is_incorrect_even_if_letter_matches(self):
        answer = {"pred": "C", "answer": "C", "error": None}
        metric = {"finish_reason": "length", "error": None}

        self.assertFalse(answer_is_correct(answer, metric))

    def test_stopped_matching_answer_is_correct(self):
        answer = {"pred": "C", "answer": "C", "error": None}
        metric = {"finish_reason": "stop", "error": None}

        self.assertTrue(answer_is_correct(answer, metric))


if __name__ == "__main__":
    unittest.main()
