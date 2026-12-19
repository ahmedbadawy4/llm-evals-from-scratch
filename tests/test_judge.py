import pytest

from evalkit.dataset import Case
from evalkit.judge import (
    LLMJudge,
    Rubric,
    agreement,
    build_judge_prompt,
    cohens_kappa,
    compare_pair,
    parse_verdict,
    parse_winner,
)
from evalkit.models import Completion, FunctionModel

RUBRIC = Rubric("helpful", "The answer helps the user.")
CASE = Case("c", "How do I reset it?", "Use the reset button")


class Cycle:
    """Returns the given replies in turn, to play a judge that is not consistent."""

    name = "cycle"

    def __init__(self, replies: list[str]) -> None:
        self._replies = replies
        self._i = 0

    def complete(self, prompt: str) -> Completion:
        reply = self._replies[self._i % len(self._replies)]
        self._i += 1
        return Completion(text=reply)


def test_prompt_contains_the_pieces() -> None:
    prompt = build_judge_prompt(CASE, "Press reset", RUBRIC)
    assert "helps the user" in prompt and "Reference answer: Use the reset button" in prompt
    assert "Answer to grade: Press reset" in prompt and "SCORE:" in prompt


def test_parse_verdict() -> None:
    ok = parse_verdict("SCORE: 4\nREASON: clear and short")
    assert (ok.score, ok.reason) == (4, "clear and short")
    assert parse_verdict("I would say 4 out of 5").score is None
    assert parse_verdict("SCORE: 9\nREASON: x").score is None
    assert parse_verdict("SCORE: 0\nREASON: x").score is None
    assert parse_verdict("SCORE: 4 because it is good").score is None


def test_judge_maps_the_scale_to_zero_one() -> None:
    for text, value in (("SCORE: 1", 0.0), ("SCORE: 3", 0.5), ("SCORE: 5", 1.0)):
        judge = LLMJudge(Cycle([f"{text}\nREASON: r"]), RUBRIC)
        assert judge.score(CASE, "a").value == value
        assert judge.name == "judge_helpful"


def test_an_unparseable_reply_scores_zero_and_says_so() -> None:
    result = LLMJudge(FunctionModel("j", lambda p: "great answer!"), RUBRIC).score(CASE, "a")
    assert result.value == 0.0 and "could not be parsed" in result.detail


def test_votes_use_the_median_and_ignore_garbled_replies() -> None:
    model = Cycle(["SCORE: 5\nREASON: a", "SCORE: 1\nREASON: b", "SCORE: 5\nREASON: c", "garbage"])
    result = LLMJudge(model, RUBRIC, votes=4).score(CASE, "x")
    assert result.value == 1.0 and "1 of 4 replies unparseable" in result.detail


def test_parse_winner() -> None:
    assert parse_winner("WINNER: A") == "first"
    assert parse_winner("winner: tie") == "tie"
    assert parse_winner("A is better") is None


def _prefers_longer(prompt: str) -> str:
    a = prompt.split("Answer A: ")[1].split("\n")[0]
    b = prompt.split("Answer B: ")[1].split("\n")[0]
    return "WINNER: A" if len(a) > len(b) else "WINNER: B"


def test_pairwise_keeps_a_verdict_that_survives_the_swap() -> None:
    judge = FunctionModel("j", _prefers_longer)
    won = compare_pair(judge, CASE, "a long and detailed answer", "short", "helpful")
    assert (won.winner, won.consistent) == ("a", True)
    lost = compare_pair(judge, CASE, "short", "a long and detailed answer", "helpful")
    assert (lost.winner, lost.consistent) == ("b", True)


def test_pairwise_catches_a_judge_that_always_picks_the_first() -> None:
    biased = FunctionModel("j", lambda p: "WINNER: A")
    result = compare_pair(biased, CASE, "one", "two", "helpful")
    assert (result.winner, result.consistent) == ("tie", False)


def test_pairwise_unparseable_is_an_inconsistent_tie() -> None:
    result = compare_pair(FunctionModel("j", lambda p: "hmm"), CASE, "one", "two", "x")
    assert (result.winner, result.consistent) == ("tie", False)


def test_agreement_and_kappa() -> None:
    human = [1, 1, 0, 0]
    judge = [1, 0, 0, 0]
    assert agreement(human, judge) == 0.75
    assert cohens_kappa(human, judge) == pytest.approx(0.5)
    assert cohens_kappa(human, human) == 1.0


def test_kappa_exposes_a_judge_that_always_says_pass() -> None:
    human = ["pass"] * 9 + ["fail"]
    lazy = ["pass"] * 10
    assert agreement(human, lazy) == 0.9
    assert cohens_kappa(human, lazy) == pytest.approx(0.0)


def test_agreement_needs_equal_non_empty_lists() -> None:
    with pytest.raises(ValueError, match="same, non-zero length"):
        agreement([1], [1, 2])
    with pytest.raises(ValueError, match="same, non-zero length"):
        agreement([], [])
