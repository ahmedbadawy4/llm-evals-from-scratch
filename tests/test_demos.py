import pytest

from evalkit.demo import policy_qa, triage
from evalkit.gate import score_run
from evalkit.runner import run


def test_triage_baseline_is_perfect_on_dev_and_weak_on_test() -> None:
    suite = triage.suite()
    scores = score_run(run(suite.dataset, triage.baseline, suite.template), suite.dataset, suite.metrics)
    by_split = {"dev": [], "test": []}  # type: dict[str, list[float]]
    for case in suite.dataset:
        by_split[case.split].append(scores.values["exact_match"][case.id])
    assert sum(by_split["dev"]) / len(by_split["dev"]) == 1.0
    assert sum(by_split["test"]) / len(by_split["test"]) == 0.25
    assert scores.mean("exact_match") == pytest.approx(21 / 24)


def test_triage_versions_have_the_documented_scores() -> None:
    suite = triage.suite()
    for model, expected in ((triage.candidate, 16 / 24), (triage.tweaked, 22 / 24)):
        scores = score_run(run(suite.dataset, model, suite.template), suite.dataset, suite.metrics)
        assert scores.mean("exact_match") == pytest.approx(expected)


def test_policy_systems_differ_only_in_the_quotes() -> None:
    suite = policy_qa.suite()
    good = score_run(run(suite.dataset, policy_qa.grounded, suite.template), suite.dataset, suite.metrics)
    bad = score_run(run(suite.dataset, policy_qa.misquoting, suite.template), suite.dataset, suite.metrics)
    for metric in ("contains", "judge_correct"):
        assert good.mean(metric) == bad.mean(metric) == 1.0
    assert good.mean("citation_quotes") == 1.0 and bad.mean("citation_quotes") == 0.0


def test_policy_retriever_finds_the_passages() -> None:
    from evalkit.retrieval import evaluate_retriever

    out = evaluate_retriever(policy_qa.retriever(), policy_qa.suite().dataset, k=3)
    assert out["recall"] > 0.8
