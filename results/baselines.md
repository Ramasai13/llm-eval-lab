# Baseline results: Telugu-English code-switch intent (20 cases)

| System | Correct | Accuracy | Mean latency |
|---|---|---|---|
| majority baseline | 4/20 | 20.0% | 0.00 ms |
| keyword baseline | 20/20 | 100.0% | 0.01 ms |

Note: the keyword list was hand-written for this vocabulary, so 100%
here is a ceiling on a smoke test, not a benchmark result. The
held-out expansion in the roadmap is where a model has to earn
its cost and latency. Failures are listed in
the run output, not hidden.
