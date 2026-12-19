# Chapter 3: Deterministic metrics

**Code:** [`src/evalkit/metrics.py`](../src/evalkit/metrics.py)

## The problem

"Is this answer good?" has no single answer. But many of the questions inside it have a rule: is it valid JSON, does it contain the right number, is the quoted evidence really in the source. Rules are cheap, repeatable and easy to trust.

## What we build

A metric has a `name` and a `score(case, output)` that returns a `Score`: a value from 0 to 1 and a reason. The reason matters: it is what lets chapter 8 group failures.

| Metric | Checks |
|---|---|
| `ExactMatch` | the output equals the expected text after normalization |
| `TokenF1` | word overlap with the expected text, so a rambling and a too-short answer both lose points |
| `Contains` | the share of required phrases that appear |
| `RegexMatch` | a pattern is found |
| `JsonValid` | the whole output is a JSON object with the required keys |
| `NumericClose` | the last number is within a tolerance |
| `CitationQuotes` | every quoted passage really appears, word for word, in the source |
| `LengthBudget` | the answer fits a word budget |

A case that lacks what a metric needs (an `ExactMatch` on a case with no expected value) raises `MetricError`. A dataset bug should be loud, not a quiet zero.

`CitationQuotes` is a rule, not a model. It catches fabricated evidence. It does not catch a real quote used to support the wrong claim; chapter 5 is for that.

## Try it

```python
from evalkit.dataset import Case
from evalkit.metrics import CitationQuotes, TokenF1

case = Case("c", "How many days?", "25 days", context=("New employees receive 25 days of paid vacation.",))
print(TokenF1().score(case, "about 25 days").value)
print(CitationQuotes().score(case, 'It says "employees get unlimited leave".'))
```

## Exercises

1. Write a `Metric` that checks that the answer does not mention a forbidden word.
2. Give `ExactMatch` a list of accepted answers.
3. `NumericClose` takes the last number in the answer. When is that the wrong choice?
