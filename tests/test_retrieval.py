import pytest

from evalkit.dataset import Case, Dataset
from evalkit.retrieval import (
    KeywordRetriever,
    evaluate_retriever,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_precision_recall_and_rank() -> None:
    retrieved = ["a", "b", "c"]
    assert precision_at_k(retrieved, {"b"}, 3) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, {"b"}, 3) == 1.0
    assert recall_at_k(retrieved, {"b", "z"}, 3) == 0.5
    assert recall_at_k(retrieved, {"c"}, 2) == 0.0
    assert reciprocal_rank(retrieved, {"b"}) == 0.5
    assert reciprocal_rank(retrieved, {"z"}) == 0.0
    assert precision_at_k(retrieved, {"a"}, 0) == 0.0
    assert recall_at_k(retrieved, set(), 3) == 0.0


def test_ndcg_prefers_the_best_document_first() -> None:
    gains = {"a": 2.0, "b": 1.0}
    assert ndcg_at_k(["a", "b"], gains, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["b", "a"], gains, 2) == pytest.approx(0.8597, abs=1e-3)
    assert ndcg_at_k(["x", "y"], gains, 2) == 0.0
    assert ndcg_at_k(["a"], {}, 2) == 0.0


def test_keyword_retriever_ranks_by_shared_words() -> None:
    r = KeywordRetriever({"d1": "red apples grow", "d2": "blue cars drive", "d3": "red cars race"})
    assert r.retrieve("red cars", 3) == ["d3", "d1", "d2"]
    assert r.retrieve("nothing matches zzz", 3) == []
    assert r.retrieve("red", 1) == ["d1"]


def test_evaluate_retriever_averages_over_cases() -> None:
    corpus = {"d1": "apples are red", "d2": "cars are fast", "d3": "tea is hot"}
    data = Dataset(
        "d",
        (
            Case("a", "red apples", metadata={"relevant": ["d1"]}),
            Case("b", "hot tea", metadata={"relevant": {"d3": 2, "d2": 1}}),
            Case("skipped", "no labels"),
        ),
    )
    out = evaluate_retriever(KeywordRetriever(corpus), data, k=2)
    assert out["recall"] == pytest.approx((1.0 + 0.5) / 2)
    assert out["mrr"] == pytest.approx(1.0)
    assert set(out) == {"precision", "recall", "mrr", "ndcg"}


def test_evaluate_retriever_needs_labels() -> None:
    with pytest.raises(ValueError, match="relevant"):
        evaluate_retriever(KeywordRetriever({}), Dataset("d", (Case("a", "q"),)))
