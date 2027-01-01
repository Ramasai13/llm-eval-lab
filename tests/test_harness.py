import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_eval_lab import (
    EvalCase,
    cost_per_1k_from_pricing,
    keyword_baseline,
    load_cases,
    majority_baseline,
    run_eval,
)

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


    def test_cost_column_defaults_to_free_and_scales_per_1k(self):
        cases = [EvalCase("1", "hi", "greeting")]
        free = run_eval("keyword", lambda _t: "greeting", cases)
        self.assertEqual(free.cost_usd_per_1k, 0.0)
        self.assertIn("$0.0000", free.markdown_row())
        paid = run_eval("model", lambda _t: "greeting", cases,
                        cost_per_call_usd=0.0002)
        self.assertAlmostEqual(paid.cost_usd_per_1k, 0.2)
        self.assertIn("$0.2000", paid.markdown_row())

    def test_cost_from_token_pricing(self):
        # 100 input + 10 output tokens at $1/$5 per 1M -> $0.00015/call.
        self.assertAlmostEqual(cost_per_1k_from_pricing(100, 10, 1.0, 5.0), 0.15)
        with self.assertRaises(ValueError):
            cost_per_1k_from_pricing(-1, 10, 1.0, 5.0)
        with self.assertRaises(ValueError):
            run_eval("x", lambda _t: "greeting",
                     [EvalCase("1", "hi", "greeting")], cost_per_call_usd=-0.1)


if __name__ == "__main__":
    unittest.main()
