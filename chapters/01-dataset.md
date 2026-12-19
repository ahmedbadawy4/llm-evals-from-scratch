# Chapter 1: The dataset

**Code:** [`src/evalkit/dataset.py`](../src/evalkit/dataset.py)

## The problem

Every number an evaluation produces is a statement about its cases. If the cases are untracked, duplicated or silently edited, the numbers mean nothing. Most evaluation bugs are dataset bugs.

## What we build

- `Case`: an id, an input, an optional expected answer, optional source passages (`context`), tags and a split.
- `Dataset`: an ordered set of cases with unique ids, read from and written to JSON Lines, one case per line, so a change shows up in a normal code review.
- A **version**: a short hash of the content. Edit one word of one case and the version changes. Later chapters refuse to compare runs made on different versions.
- **Validation on load**: an unknown field (a typo such as `expectd`) or a wrong type fails with the file name and line number, instead of becoming a silent `None`.
- **Stable splits**: `assign_split` decides `dev` or `test` from a hash of the case id. A random shuffle moves cases between the sets every time you add one. A hash never moves an existing case, so your held-out set stays held out.

## Try it

```python
from evalkit.dataset import Case, Dataset, with_splits

cases = tuple(Case(f"q{i}", f"Question {i}?", f"Answer {i}") for i in range(10))
dataset = with_splits(Dataset("demo", cases), test_fraction=0.3)
print(dataset.version, len(dataset.select(split="test")))
```

## Exercises

1. Change one letter of one case and print the version before and after.
2. Add 100 more cases with `with_splits` and check that the first 10 keep their split.
3. Add a `difficulty` field to `Case`. What else has to change for it to survive a save and a load?
