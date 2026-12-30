import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_eval_lab import EvalCase, keyword_baseline, load_cases, majority_baseline, run_eval

ROOT = Path(__file__).resolve().parents[1]


class HarnessTests(unittest.TestCase):
    def test_dataset_loads_and_is_balanced_enough(self):
        cases = load_cases(ROOT / "data" / "telugu_code_switch_intent.jsonl")
        self.assertEqual(len(cases), 20)
        self.assertEqual(len({c.id for c in cases}), 20)

    def test_scoring_normalizes_case_and_punctuation(self):
        cases = [EvalCase("1", "hi", "greeting")]
        report = run_eval("stub", lambda _t: "Greeting.", cases)
        self.assertEqual(report.accuracy, 1.0)

    def test_failures_are_reported_not_hidden(self):
        cases = [EvalCase("1", "hi", "greeting"), EvalCase("2", "biryani?", "food")]
        report = run_eval("stub", lambda _t: "greeting", cases)
        self.assertEqual(report.correct, 1)
        self.assertEqual(report.failures[0]["id"], "2")

    def test_keyword_baseline_beats_majority_on_dataset(self):
        cases = load_cases(ROOT / "data" / "telugu_code_switch_intent.jsonl")
        majority = run_eval("majority", majority_baseline(cases), cases)
        keyword = run_eval("keyword", keyword_baseline(cases), cases)
        self.assertGreater(keyword.accuracy, majority.accuracy)


if __name__ == "__main__":
    unittest.main()
