import pytest

from evalkit.dataset import Case, Dataset
from evalkit.gate import Rule, compare, evaluate_gate, score_run
from evalkit.metrics import ExactMatch
from evalkit.models import Completion, FunctionModel, PriceList
from evalkit.report import (
    cluster_failures,
    cost_summary,
    latency_percentiles,
    render_markdown,
    slice_breakdown,
    worst_cases,
)
from evalkit.runner import Record, RunResult, run


def data() -> Dataset:
    return Dataset(
        "d",
        (
            Case("a", "q-a", "yes", tags=("easy",)),
            Case("b", "q-b", "yes", tags=("easy",)),
            Case("c", "q-c", "yes", tags=("hard",)),
            Case("d", "q-d", "yes", tags=("hard",)),
        ),
    )


def model(wrong: set[str]) -> FunctionModel:
    return FunctionModel(
        "m", lambda p: "no" if p.removeprefix("q-") in wrong else "yes", PriceList(1_000_000, 1_000_000)
    )


def scored(wrong: set[str]):  # type: ignore[no-untyped-def]
    d = data()
    result = run(d, model(wrong))
    return result, score_run(result, d, [ExactMatch()])


def test_latency_ignores_cache_hits_and_failures() -> None:
    def rec(i: str, **kw: object) -> Record:
        return Record(i, "p", Completion(text="x", **kw), 1)  # type: ignore[arg-type]

    result = RunResult(
        "m",
        "d",
        "v",
        (
            rec("1", latency_s=0.1),
            rec("2", latency_s=0.3),
            rec("3", latency_s=9.0, cached=True),
            rec("4", latency_s=5.0, error="x"),
        ),
    )
    out = latency_percentiles(result)
    assert out["p50"] == pytest.approx(0.2) and out["max"] == 0.3
    assert latency_percentiles(RunResult("m", "d", "v", ())) == {}


def test_cost_per_correct_answer() -> None:
    result, scores = scored({"b"})
    summary = cost_summary(result, scores, "exact_match", 0.5)
    assert summary.correct == 3 and summary.calls == 4 and summary.cached_calls == 0
    assert summary.total_usd == pytest.approx(summary.input_tokens + summary.output_tokens)
    assert summary.cost_per_correct_usd == pytest.approx(summary.total_usd / 3)


def test_cost_per_correct_is_none_when_nothing_is_correct() -> None:
    result, scores = scored({"a", "b", "c", "d"})
    assert cost_summary(result, scores, "exact_match").cost_per_correct_usd is None


def test_slices_show_where_the_failures_are() -> None:
    _, scores = scored({"c", "d"})
    assert slice_breakdown(data(), scores, "exact_match") == {"easy": (2, 1.0), "hard": (2, 0.0)}


def test_worst_cases_and_clusters() -> None:
    _, scores = scored({"b", "c"})
    worst = worst_cases(scores, "exact_match", 2)
    assert [w[0] for w in worst] == ["b", "c"] and "expected" in worst[0][2]
    clusters = cluster_failures(scores, "exact_match")
    assert list(clusters) == ["expected 'yes'"] and clusters["expected 'yes'"] == ["b", "c"]
    assert cluster_failures(scores, "exact_match", threshold=0.0) == {}


def test_markdown_report_has_every_section() -> None:
    _, base = scored(set())
    cand_result, cand = scored({"c", "d"})
    comparison = compare(base, cand)
    gate = evaluate_gate(cand, [Rule("exact_match", min_score=0.9)], comparison)
    text = render_markdown(cand_result, data(), cand, comparison, gate, primary="exact_match")
    for heading in (
        "# Evaluation report",
        "## Scores",
        "## By tag",
        "## Latency and cost",
        "## Failures",
        "## Against the baseline",
        "## Gate: FAILED",
    ):
        assert heading in text
    assert "| hard | 2 | 0.000 |" in text and "FAIL exact_match" in text


def test_markdown_without_comparison_or_gate() -> None:
    result, scores = scored(set())
    text = render_markdown(result, data(), scores)
    assert "Gate" not in text and "Against the baseline" not in text and "## Failures" not in text
