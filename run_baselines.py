"""Run the free baselines and write results/baselines.md.

Model runs plug in the same way: wrap any local/hosted model as a
``str -> str`` callable and pass it to run_eval with the same cases.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from llm_eval_lab import keyword_baseline, load_cases, majority_baseline, run_eval

ROOT = Path(__file__).parent


def main() -> None:
    cases = load_cases(ROOT / "data" / "telugu_code_switch_intent.jsonl")
    reports = [
        run_eval("majority baseline", majority_baseline(cases), cases),
        run_eval("keyword baseline", keyword_baseline(cases), cases),
    ]
    lines = [
        "# Baseline results: Telugu-English code-switch intent (20 cases)",
        "",
        "| System | Correct | Accuracy | Mean latency | Cost / 1k |",
        "|---|---|---|---|---|",
        *[r.markdown_row() for r in reports],
        "",
        "Note: the keyword list was hand-written for this vocabulary, so 100%",
        "here is a ceiling on a smoke test, not a benchmark result. The",
        "held-out expansion in the roadmap is where a model has to earn",
        "its cost and latency. Failures are listed in",
        "the run output, not hidden.",
        "",
    ]
    for report in reports:
        print(report.markdown_row())
        for failure in report.failures:
            print(f"  miss {failure['id']}: expected {failure['expected']}, got {failure['got']}")
    (ROOT / "results" / "baselines.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
