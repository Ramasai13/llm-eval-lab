"""Small, honest LLM eval experiments: labelled sets, deterministic
scoring first, results reported as measured."""

from .harness import (
    EvalCase,
    Report,
    cost_per_1k_from_pricing,
    keyword_baseline,
    load_cases,
    majority_baseline,
    run_eval,
)

__all__ = [
    "EvalCase",
    "Report",
    "cost_per_1k_from_pricing",
    "keyword_baseline",
    "load_cases",
    "majority_baseline",
    "run_eval",
]
__version__ = "0.1.0"
