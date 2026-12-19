# Chapter 6: Is the difference real?

**Code:** [`src/evalkit/stats.py`](../src/evalkit/stats.py)

## The problem

A system scores 78% on one run and 81% on the next. Did it improve, or did the cases and the sampling move a little? Without an answer, a team celebrates noise and ships regressions.

## What we build

Everything uses the standard library. Resampling does the work that formulas do in a textbook, and it assumes nothing about the shape of the scores.

- `bootstrap_ci`: a confidence interval for a mean, from resampling the cases with replacement.
- `wilson_interval`: an interval for a pass rate that stays sound for small sets and for rates near 0 or 1.
- `paired_bootstrap`: compares two systems on the **same cases**. Pairing cancels the case-to-case difficulty, so a smaller real change becomes visible.
- `paired_permutation_p`: the p-value of "the systems are the same", from random sign flips of the per-case differences.
- `min_detectable_difference` and `required_sample_size`: how large a change your set can show, and how many cases you need for the change you care about.

Resampling is seeded, so a CI run gives the same answer every time.

## Try it

```python
from evalkit.stats import paired_bootstrap, required_sample_size

baseline = [1.0, 0.0, 1.0, 1.0, 0.0] * 8
candidate = [1.0, 1.0, 1.0, 1.0, 0.0] * 8
result = paired_bootstrap(baseline, candidate)
print(round(result.mean_diff, 2), result.ci_low > 0)
print(required_sample_size(0.05, 0.3))
```

## Exercises

1. Halve the number of cases in the example. Does the interval still exclude zero?
2. Run the same fake model with a random answer 10 times. How wide is the spread of the mean?
3. You want to detect a 3-point improvement. How many cases do you need if the per-case differences have a standard deviation of 0.3?
