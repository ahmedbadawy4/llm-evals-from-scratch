# Chapter 9: Test-set hygiene

**Code:** [`src/evalkit/hygiene.py`](../src/evalkit/hygiene.py)

## The problem

A perfect score on a bad test set is worth nothing. A set goes wrong in quiet ways.

## What we build

- `find_duplicates`: the same question twice, or almost, found by word n-gram overlap (Jaccard similarity) on the normalized text. A duplicate counts one case twice.
- `split_leakage`: duplicates that sit in different splits. If you tune on dev, a copy in test is no longer held out.
- `contamination`: cases whose input mostly appears word for word in a reference text, such as your few-shot examples or a fine-tuning set. A model that has seen the question may answer from memory, which tests recall and not skill.
- `label_audit`: cases without an expected value, untagged cases and the label balance. A high imbalance ratio means an average can look good while a small class fails.
- `diff_datasets`: what changed between two versions, by case id.

`evalkit hygiene --dataset file.jsonl --strict` runs the checks and exits with 1 on a finding.

## Try it

```python
from evalkit.dataset import Case, Dataset
from evalkit.hygiene import find_duplicates

dataset = Dataset(
    "demo",
    (
        Case("a", "What is the refund policy for annual plans?"),
        Case("b", "what is the refund policy for annual plans"),
    ),
)
print(find_duplicates(dataset)[0].similarity)
```

## Exercises

1. Reword a case lightly. At what threshold does `find_duplicates` stop seeing it?
2. Add a `--baseline-dataset` option to the command line that prints `diff_datasets`.
3. Which of these checks would you run on every pull request, and which once a month?
