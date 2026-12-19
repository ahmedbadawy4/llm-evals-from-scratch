# Chapter 2: Models and the runner

**Code:** [`models.py`](../src/evalkit/models.py), [`cache.py`](../src/evalkit/cache.py), [`runner.py`](../src/evalkit/runner.py)

## The problem

A model call is slow, costs money, fails now and then, and returns slightly different text each time. An evaluation that calls the provider directly is slow, expensive and not repeatable.

## What we build

- A **model interface**: anything with a `name` and a `complete(prompt)` method that returns a `Completion` (text, token counts, latency, cost, error). A real provider SDK goes behind it in a few lines. The fakes in this repository are plain functions, so every test is free and instant.
- A **runner** that renders a prompt per case, calls the model on several threads, retries failures, and returns every call as a record in dataset order.
- **Raw outputs are kept, scoring is separate.** You can change a metric and re-score without calling the model again.
- A **response cache** keyed by model and prompt. A rerun is free and identical, which is what a CI check needs. Failed calls are never cached.
- **Cost** from a `PriceList` that you supply. The repository ships no prices.

A note on timeouts: a Python thread cannot be stopped from outside, so the runner checks the latency after the call returns and counts a slow call as failed. A real SDK should also be given its own timeout argument.

## Try it

```python
from evalkit.dataset import Case, Dataset
from evalkit.models import FunctionModel, PriceList
from evalkit.runner import run

dataset = Dataset("demo", (Case("a", "2+2?", "4"), Case("b", "3+3?", "6")))
model = FunctionModel("calculator", lambda prompt: "4" if "2+2" in prompt else "7", PriceList(1.0, 2.0))
result = run(dataset, model, "Answer briefly: {input}")
print([r.completion.text for r in result.records])
```

## Exercises

1. Wrap `model` in `CachedModel` and run twice. Which calls are marked `cached`?
2. Use `FlakyModel` to make the first call of every prompt fail. How many retries does the run need?
3. Write a `Model` for a real provider SDK. Where do the token counts and the cost come from?
