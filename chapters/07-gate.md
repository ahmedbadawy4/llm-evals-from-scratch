# Chapter 7: Scoring, comparing and the gate

**Code:** [`src/evalkit/gate.py`](../src/evalkit/gate.py)

## The problem

Numbers on a screen do not stop a bad change. A gate does: it turns a comparison into pass or fail that a CI job can act on. A gate that fails on every wobble is switched off within a week, so it has to know the difference between a regression and noise.

## What we build

- `score_run`: scores every record. A failed model call scores 0 on every metric and is listed under `errors`, so a provider outage cannot look like a quality result. It refuses to score a run against a dataset whose version has changed.
- `compare`: a paired comparison per metric on the cases both runs have, with an interval and a verdict: `better`, `worse` or `no clear change`.
- `Rule` and `evaluate_gate`: for each metric a **floor** (`min_score`), a **regression budget** (`max_regression`) and `noise_aware`. With `noise_aware` a drop counts only when the interval is entirely below zero, so a drop inside the noise passes with a note, and a real one fails with the numbers. Both a floor failure and a regression are reported together.
- Runs on different dataset versions are never compared.

## Try it

```python
from evalkit.dataset import Case, Dataset
from evalkit.gate import Rule, compare, evaluate_gate, score_run
from evalkit.metrics import ExactMatch
from evalkit.models import FunctionModel
from evalkit.runner import run

dataset = Dataset("demo", tuple(Case(f"c{i}", f"q{i}", "yes") for i in range(30)))
good = run(dataset, FunctionModel("v1", lambda p: "yes"))
worse = run(dataset, FunctionModel("v2", lambda p: "no" if int(p[1:]) % 3 == 0 else "yes"))
metrics = [ExactMatch()]
before, after = score_run(good, dataset, metrics), score_run(worse, dataset, metrics)
verdict = evaluate_gate(after, [Rule("exact_match", max_regression=0.02)], compare(before, after))
print(verdict.passed)
print(verdict.results[0].message)
```

## Exercises

1. Make `v2` wrong on one case only. Does the gate pass? Set `noise_aware=False` and run it again.
2. Add a second metric and give it its own rule.
3. Add a rule that is judged per tag, so a small class cannot fail unseen behind a good average.
