import pytest

from evalkit.dataset import Case, Dataset
from evalkit.gate import Rule, Scores, compare, evaluate_gate, score_run
from evalkit.metrics import ExactMatch
from evalkit.models import Completion, FunctionModel
from evalkit.runner import run


def dataset(n: int = 40) -> Dataset:
    return Dataset("d", tuple(Case(f"c{i:02d}", f"q{i}", "yes") for i in range(n)))


def scores(values: list[float], model: str = "m", version: str = "v1") -> Scores:
    by_case = {f"c{i:02d}": v for i, v in enumerate(values)}
    return Scores(model, version, {"exact_match": by_case}, {"exact_match": {}}, frozenset())


def test_score_run_scores_every_case() -> None:
    d = dataset(4)
    answers = {"q0": "yes", "q1": "no", "q2": "yes", "q3": "yes"}
    result = run(d, FunctionModel("m", lambda p: answers[p]))
    s = score_run(result, d, [ExactMatch()])
    assert s.mean("exact_match") == 0.75
    assert "expected" in s.details["exact_match"]["c01"]


def test_a_failed_call_scores_zero_and_is_listed() -> None:
    class Broken:
        name = "broken"

        def complete(self, prompt: str) -> Completion:
            return Completion(text="", error="down")

    d = dataset(3)
    s = score_run(run(d, Broken(), retries=0), d, [ExactMatch()])
    assert s.mean("exact_match") == 0.0 and s.errors == {"c00", "c01", "c02"}
    assert "model call failed: down" in s.details["exact_match"]["c00"]


def test_scoring_against_a_changed_dataset_is_refused() -> None:
    d = dataset(3)
    result = run(d, FunctionModel("m", lambda p: "yes"))
    changed = Dataset("d", (*d.cases[:2], Case("c02", "q2", "no")))
    with pytest.raises(ValueError, match="dataset version"):
        score_run(result, changed, [ExactMatch()])
    assert score_run(result, changed, [ExactMatch()], check_version=False).mean(
        "exact_match"
    ) == pytest.approx(2 / 3)


def test_metric_names_must_be_unique() -> None:
    d = dataset(2)
    result = run(d, FunctionModel("m", lambda p: "yes"))
    with pytest.raises(ValueError, match="unique"):
        score_run(result, d, [ExactMatch(), ExactMatch()])


def test_compare_finds_a_clear_regression() -> None:
    comparison = compare(scores([1.0] * 40), scores([1.0] * 20 + [0.0] * 20))
    row = comparison.get("exact_match")
    assert row is not None and row.verdict == "worse" and row.diff == -0.5 and row.n == 40
    assert comparison.same_dataset and comparison.get("missing") is None


def test_compare_calls_noise_noise() -> None:
    baseline = [1.0, 0.0] * 20
    candidate = [1.0, 0.0] * 19 + [0.0, 0.0]
    row = compare(scores(baseline), scores(candidate)).get("exact_match")
    assert row is not None and row.verdict == "no clear change"


def test_compare_uses_only_shared_cases() -> None:
    row = compare(scores([1.0] * 40), scores([1.0] * 30)).get("exact_match")
    assert row is not None and row.n == 30


def test_gate_fails_on_a_significant_drop() -> None:
    base, cand = scores([1.0] * 40), scores([1.0] * 30 + [0.0] * 10)
    result = evaluate_gate(cand, [Rule("exact_match", max_regression=0.02)], compare(base, cand))
    assert not result.passed and "fell 0.250" in result.results[0].message


def test_gate_lets_a_noisy_drop_through_but_not_when_noise_awareness_is_off() -> None:
    base = scores([1.0, 0.0] * 20)
    cand = scores([1.0, 0.0] * 19 + [0.0, 0.0])
    comparison = compare(base, cand)
    lenient = evaluate_gate(cand, [Rule("exact_match", max_regression=0.0)], comparison)
    strict = evaluate_gate(cand, [Rule("exact_match", max_regression=0.0, noise_aware=False)], comparison)
    assert lenient.passed and "noise" in lenient.results[0].message
    assert not strict.passed


def test_gate_allows_a_drop_inside_the_budget() -> None:
    base = scores([1.0] * 40)
    cand = scores([1.0] * 39 + [0.0])
    comparison = compare(base, cand)
    assert evaluate_gate(cand, [Rule("exact_match", max_regression=0.05)], comparison).passed


def test_floor_and_regression_are_both_reported() -> None:
    base, cand = scores([1.0] * 40), scores([0.0] * 40)
    result = evaluate_gate(cand, [Rule("exact_match", min_score=0.5)], compare(base, cand))
    message = result.results[0].message
    assert "below the floor" in message and "fell" in message


def test_floor_only_gate_without_a_baseline() -> None:
    cand = scores([1.0] * 30 + [0.0] * 10)
    assert evaluate_gate(cand, [Rule("exact_match", min_score=0.7)]).passed
    assert not evaluate_gate(cand, [Rule("exact_match", min_score=0.9)]).passed


def test_gate_refuses_to_compare_different_dataset_versions() -> None:
    base, cand = scores([1.0] * 40, version="v1"), scores([1.0] * 40, version="v2")
    result = evaluate_gate(cand, [Rule("exact_match")], compare(base, cand))
    assert not result.passed and result.results[0].metric == "dataset"


def test_gate_fails_for_an_unscored_metric() -> None:
    result = evaluate_gate(scores([1.0] * 40), [Rule("nonexistent")])
    assert not result.passed and "not scored" in result.results[0].message
