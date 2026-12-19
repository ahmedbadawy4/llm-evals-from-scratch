# Chapter 4: Retrieval metrics

**Code:** [`src/evalkit/retrieval.py`](../src/evalkit/retrieval.py)

## The problem

When an assistant answers from documents and the answer is wrong, there are two possible causes: the right passage was never found, or it was found and misread. Scoring only the final answer cannot tell them apart.

## What we build

Metrics that take a ranked list of document ids and the ids that count as relevant:

- `precision_at_k`: how much of what you retrieved is relevant.
- `recall_at_k`: how much of what is relevant you retrieved.
- `reciprocal_rank`: 1 over the rank of the first relevant result. Averaged over cases it is the MRR.
- `ndcg_at_k`: handles graded relevance (2 for the exact passage, 1 for a related one) and rewards putting the best document first.
- `evaluate_retriever`: averages all four over a dataset whose cases list their relevant documents in `metadata["relevant"]`.

`KeywordRetriever` is a stand-in that ranks by shared words, so the examples run with no index. Any object with `retrieve(query, k)` works.

## Try it

```python
from evalkit.retrieval import KeywordRetriever

retriever = KeywordRetriever({"d1": "red apples", "d2": "fast cars"})
print(retriever.retrieve("fast red cars", 2))
```

## Exercises

1. For a case with two relevant documents, retrieve them at ranks 1 and 5 and at ranks 1 and 2. How do the four metrics differ?
2. Run `evalkit demo policy` and find which question the keyword retriever misses.
3. Plug in a real retriever. Does a better recall@3 always give a better answer score?
