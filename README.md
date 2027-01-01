# llm-eval-lab

Small, honest LLM eval experiments. Labelled sets, deterministic scoring first, results reported as measured — including where a hand-written baseline beats the model.

## Experiment 1: Telugu-English code-switch intent

20 hand-written, hand-labelled sentences mixing Telugu (Roman script) and English, classified into greeting / food / travel / work / family. This is the language mix I actually hear from family and friends, and the audience of my Zero Jargon Daily channel — a good place to test whether a model earns its keep over simple rules.

```bash
python3 run_baselines.py
```

Measured baseline results live in [results/baselines.md](results/baselines.md). The keyword list was hand-written for this vocabulary, so its 100% is a ceiling on a smoke test, not a benchmark result. The rule of the lab: **on the held-out expansion, a model must match or beat the keyword baseline** to justify its cost and latency. Majority-class is the floor; keyword rules are free, instant, and explainable, so they are the bar.

## How a model plugs in

A system under test is any `str -> str` callable — a local Ollama model, a Hugging Face free-tier endpoint, or a prompt template. Same cases, same scorer, latency recorded per run:

```python
from llm_eval_lab import load_cases, run_eval

cases = load_cases("data/telugu_code_switch_intent.jsonl")
report = run_eval("my-model", lambda text: my_model_classify(text), cases)
print(report.markdown_row(), report.failures)
```

## Design notes

- **Deterministic scoring before LLM judges.** Exact label match after normalization. A judge model is another system to evaluate, not a free oracle.
- **Failures are printed, not hidden.** Every miss shows input, expected, and actual.
- **Small and labelled by hand beats large and scraped** for a first signal, as long as the size is stated plainly. 20 cases is a smoke test, not a benchmark — the roadmap grows it.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## Roadmap

- [ ] Grow the set to 200 cases with a held-out split
- [ ] First model run: a small open model via Ollama, same harness
- [x] Cost column: dollars per 1k classifications next to accuracy (baselines are $0; `cost_per_1k_from_pricing` converts per-1M-token model pricing using measured average token counts)
- [ ] Publish the dataset card on Hugging Face

## License

MIT
