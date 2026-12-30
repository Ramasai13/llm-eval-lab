"""Eval harness: deterministic checks before any LLM judge.

A system under test is any callable ``str -> str``. That keeps the harness
honest across baselines, local models (Ollama), and hosted free tiers:
same cases, same scorer, cost and latency recorded per run.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

System = Callable[[str], str]


@dataclass
class EvalCase:
    id: str
    input: str
    expected: str
    tags: list[str] = field(default_factory=list)


@dataclass
class Report:
    system_name: str
    total: int
    correct: int
    accuracy: float
    mean_latency_ms: float
    failures: list[dict]

    def markdown_row(self) -> str:
        return (
            f"| {self.system_name} | {self.correct}/{self.total} | "
            f"{self.accuracy:.1%} | {self.mean_latency_ms:.2f} ms |"
        )


def load_cases(path: str | Path) -> list[EvalCase]:
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            cases.append(EvalCase(row["id"], row["input"], row["expected"], row.get("tags", [])))
    return cases


def normalize(text: str) -> str:
    return " ".join(text.strip().lower().strip(".!?").split())


def run_eval(name: str, system: System, cases: list[EvalCase]) -> Report:
    failures, latencies, correct = [], [], 0
    for case in cases:
        start = time.perf_counter()
        output = system(case.input)
        latencies.append((time.perf_counter() - start) * 1000)
        if normalize(output) == normalize(case.expected):
            correct += 1
        else:
            failures.append({"id": case.id, "input": case.input, "expected": case.expected, "got": output})
    return Report(
        system_name=name,
        total=len(cases),
        correct=correct,
        accuracy=correct / len(cases) if cases else 0.0,
        mean_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
        failures=failures,
    )


def majority_baseline(cases: list[EvalCase]) -> System:
    """Always predict the most common label. The floor any model must beat."""
    label = Counter(c.expected for c in cases).most_common(1)[0][0]
    return lambda _text: label


KEYWORDS = {
    "greeting": ["hello", "hi", "namaste", "bagunnava", "ela unnav"],
    "food": ["tiffin", "biryani", "coffee", "tinnava", "annam", "chai"],
    "travel": ["flight", "train", "bus", "vellali", "airport", "ticket"],
    "work": ["meeting", "deploy", "office", "code", "deadline", "call"],
    "family": ["amma", "nanna", "akka", "anna", "intiki", "pillalu"],
}


def keyword_baseline(_cases: list[EvalCase] | None = None) -> System:
    """Hand-written keyword classifier: a strong, free, explainable baseline."""

    def classify(text: str) -> str:
        lowered = text.lower()
        scores = {label: sum(word in lowered for word in words) for label, words in KEYWORDS.items()}
        best = max(scores, key=lambda label: scores[label])
        return best if scores[best] > 0 else "greeting"

    return classify
