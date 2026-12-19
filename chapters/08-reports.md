# Chapter 8: Reports, slices, latency and cost

**Code:** [`src/evalkit/report.py`](../src/evalkit/report.py)

## The problem

One average hides the story. You need to know where the failures are, what kinds there are, what a call costs and how long it takes.

## What we build

- `slice_breakdown`: the mean per tag. A tag with a low mean is where to look first.
- `cluster_failures`: groups failing cases by the start of their reason. Fifty failures are hard to read, three kinds of failure are not.
- `worst_cases`: the lowest-scoring cases with their reasons.
- `latency_percentiles`: p50, p95 and max of the calls that were made. Cache hits have no latency and are left out.
- `cost_summary`: total cost and **cost per correct answer**, the number to compare between models. A cheap model that is wrong half the time can cost more per correct answer than an expensive one that is right.
- `render_markdown`: one report with scores and intervals, slices, latency and cost, failure clusters, the comparison and the gate result. It is Markdown, so it can go into a pull request comment or a CI summary.

## Try it

```python
from evalkit.dataset import Case, Dataset
from evalkit.gate import score_run
from evalkit.metrics import ExactMatch
from evalkit.models import FunctionModel
from evalkit.report import slice_breakdown
from evalkit.runner import run

cases = (
    Case("a", "easy-1", "yes", tags=("easy",)),
    Case("b", "easy-2", "yes", tags=("easy",)),
    Case("c", "hard-1", "yes", tags=("hard",)),
    Case("d", "hard-2", "yes", tags=("hard",)),
)
dataset = Dataset("demo", cases)
result = run(dataset, FunctionModel("m", lambda p: "no" if p.startswith("hard") else "yes"))
scores = score_run(result, dataset, [ExactMatch()])
print(slice_breakdown(dataset, scores, "exact_match"))
```

## Exercises

1. Run `evalkit demo triage` and read the failure clusters. What single fix would help most?
2. Add p99 latency to the report.
3. Cost per correct answer depends on the threshold for "correct". Try 0.5 and 1.0 on a judge-scored metric.
