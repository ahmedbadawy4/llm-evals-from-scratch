import pytest

from evalkit.dataset import Case
from evalkit.metrics import (
    CitationQuotes,
    Contains,
    ExactMatch,
    JsonValid,
    LengthBudget,
    MetricError,
    NumericClose,
    RegexMatch,
    Score,
    TokenF1,
    normalize,
)


def case(expected: str | None = "Paris", context: tuple[str, ...] = ()) -> Case:
    return Case("c", "q", expected, context)


def test_normalize() -> None:
    assert normalize("The  Eiffel-Tower, in Paris!") == "eiffeltower in paris"


def test_score_must_be_in_range() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        Score(1.2)


def test_exact_match() -> None:
    m = ExactMatch()
    assert m.score(case(), "the paris.").value == 1.0
    miss = m.score(case(), "Lyon")
    assert miss.value == 0.0 and "Paris" in miss.detail
    assert ExactMatch(normalize_text=False).score(case(), "paris").value == 0.0


def test_a_case_without_expected_is_an_error_not_a_zero() -> None:
    with pytest.raises(MetricError, match="no 'expected'"):
        ExactMatch().score(case(None), "x")


def test_token_f1_rewards_overlap_and_punishes_padding() -> None:
    f1 = TokenF1()
    assert f1.score(case("the red car"), "red car").value == 1.0
    assert f1.score(case("red car"), "red car fast").value == pytest.approx(0.8)
    assert f1.score(case("red car"), "blue bike").value == 0.0
    assert f1.score(case("red car"), "").value == 0.0


def test_contains_scores_the_share_found() -> None:
    assert Contains().score(case("25 days"), "You get 25 days.").value == 1.0
    partial = Contains(("alpha", "beta")).score(case(), "only alpha here")
    assert partial.value == 0.5 and "beta" in partial.detail


def test_regex() -> None:
    assert RegexMatch(r"\b\d{4}\b").score(case(), "in 1999").value == 1.0
    assert RegexMatch(r"\bfoo\b").score(case(), "bar").value == 0.0


def test_json_valid() -> None:
    m = JsonValid(("a", "b"))
    assert m.score(case(), '{"a": 1, "b": 2}').value == 1.0
    assert "missing keys ['b']" in m.score(case(), '{"a": 1}').detail
    assert "not JSON" in m.score(case(), "sure! {a}").detail
    assert "not an object" in m.score(case(), "[1]").detail


def test_numeric_close() -> None:
    m = NumericClose(rel_tol=0.01)
    assert m.score(case("1200"), "That is 1,200 USD").value == 1.0
    assert m.score(case("1200"), "About 1,205.").value == 1.0
    assert m.score(case("1200"), "About 1,500").value == 0.0
    assert "no number" in m.score(case("1200"), "many").detail


def test_citation_quotes_catch_invented_evidence() -> None:
    source = ("New employees receive 25 days of paid vacation per year.",)
    m = CitationQuotes()
    real = m.score(case(context=source), 'It says "New employees receive 25 days of paid vacation".')
    fake = m.score(case(context=source), 'It says "every employee may take unlimited leave".')
    assert real.value == 1.0
    assert fake.value == 0.0 and "not in the source" in fake.detail
    mixed = m.score(
        case(context=source),
        '"New employees receive 25 days" and "staff also get a bonus every year"',
    )
    assert mixed.value == 0.5


def test_citation_quotes_without_a_quote() -> None:
    assert CitationQuotes().score(case(), "no quotes here").value == 0.0
    assert CitationQuotes(require_quote=False).score(case(), "no quotes here").value == 1.0


def test_length_budget() -> None:
    m = LengthBudget(4)
    assert m.score(case(), "one two three").value == 1.0
    long = m.score(case(), "one two three four five six seven eight")
    assert long.value == 0.5 and "budget" in long.detail
