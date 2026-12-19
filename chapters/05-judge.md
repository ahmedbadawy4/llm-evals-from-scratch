# Chapter 5: A model as the judge

**Code:** [`src/evalkit/judge.py`](../src/evalkit/judge.py)

## The problem

Some qualities have no rule: is the answer helpful, polite, faithful to the source. A second model can grade those. It is useful, and it is also a measuring instrument with its own errors. Treat it like one.

## What we build

- A **rubric** and a **strict reply format** (`SCORE: 4` and `REASON: ...`). A reply that breaks the format gives no score. It is never guessed from the prose.
- `LLMJudge`, a metric that maps the 1 to 5 scale onto 0 to 1. With `votes` above 1 it uses the median, which helps only when the judge model samples with some randomness.
- A **pairwise comparison with a position swap**. Judges tend to prefer whichever answer comes first. `compare_pair` asks twice with the answers in both orders and keeps only a verdict that survives the swap; otherwise the result is an inconsistent tie.
- **Calibration**: `agreement` and `cohens_kappa` against human labels. A judge that always says "pass" agrees with humans 90% of the time on a test set that is 90% passes, and tells you nothing. Kappa corrects for that: it is 0 for such a judge.

The judge in the demos is a plain function that grades by string matching. It shows the mechanics. It says nothing about how a real model behaves as a judge.

## Try it

```python
from evalkit.judge import agreement, cohens_kappa

human = ["pass", "pass", "fail", "pass", "fail", "fail"]
judge = ["pass", "pass", "pass", "pass", "fail", "fail"]
print(round(agreement(human, judge), 2), round(cohens_kappa(human, judge), 2))
```

## Exercises

1. Label 20 answers by hand, grade them with a judge, and compute kappa. What would you need before you trust it?
2. Make a judge that always prefers the longer answer. Does `compare_pair` catch it?
3. Add a second rubric (for example `polite`) and score the same answers with both.
