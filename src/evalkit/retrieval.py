"""Chapter 4: retrieval metrics.

When an assistant answers from documents, a wrong answer has two possible causes: the right
passage was never found, or it was found and misread. These metrics test the first cause on its
own. They take a ranked list of document ids and the ids that count as relevant.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Protocol

from evalkit.dataset import Dataset


class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[str]:
        """Return up to k document ids, best first."""
        ...


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """The share of the top k results that are relevant."""
    top = list(retrieved[:k])
    return sum(1 for d in top if d in relevant) / k if k > 0 else 0.0


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """The share of the relevant documents that appear in the top k."""
    if not relevant:
        return 0.0
    return len({d for d in retrieved[:k] if d in relevant}) / len(relevant)


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    """1 divided by the rank of the first relevant result, 0 when there is none."""
    for rank, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], gains: Mapping[str, float], k: int) -> float:
    """Normalized discounted cumulative gain.

    Documents can be worth different amounts (2 for the exact passage, 1 for a related one). A
    good result found at rank 1 counts more than the same result at rank 5. The score is divided
    by the best possible ordering, so 1.0 means a perfect ranking.
    """

    def dcg(values: Sequence[float]) -> float:
        return sum(v / math.log2(i + 2) for i, v in enumerate(values))

    actual = dcg([gains.get(d, 0.0) for d in retrieved[:k]])
    ideal = dcg(sorted(gains.values(), reverse=True)[:k])
    return actual / ideal if ideal > 0 else 0.0


def evaluate_retriever(retriever: Retriever, dataset: Dataset, k: int = 5) -> dict[str, float]:
    """Average the metrics over every case that lists its relevant documents.

    A case names them in metadata: "relevant": ["doc-1"] or graded {"doc-1": 2, "doc-7": 1}.
    """
    totals = {"precision": 0.0, "recall": 0.0, "mrr": 0.0, "ndcg": 0.0}
    counted = 0
    for case in dataset:
        spec = case.metadata.get("relevant")
        if not spec:
            continue
        gains = (
            {str(d): 1.0 for d in spec}
            if isinstance(spec, list)
            else {str(d): float(g) for d, g in spec.items()}
        )
        relevant = {d for d, g in gains.items() if g > 0}
        retrieved = retriever.retrieve(case.input, k)
        totals["precision"] += precision_at_k(retrieved, relevant, k)
        totals["recall"] += recall_at_k(retrieved, relevant, k)
        totals["mrr"] += reciprocal_rank(retrieved, relevant)
        totals["ndcg"] += ndcg_at_k(retrieved, gains, k)
        counted += 1
    if counted == 0:
        raise ValueError("no case lists its relevant documents in metadata['relevant']")
    return {name: value / counted for name, value in totals.items()}


class KeywordRetriever:
    """A stand-in retriever that ranks documents by how many query words they contain."""

    def __init__(self, corpus: Mapping[str, str]) -> None:
        self._docs = {doc_id: set(re.findall(r"[a-z0-9]+", text.lower())) for doc_id, text in corpus.items()}

    def retrieve(self, query: str, k: int) -> list[str]:
        words = set(re.findall(r"[a-z0-9]+", query.lower()))
        scored = sorted(
            ((len(words & terms), doc_id) for doc_id, terms in self._docs.items()),
            key=lambda pair: (-pair[0], pair[1]),
        )
        return [doc_id for hits, doc_id in scored[:k] if hits > 0]
