"""Chapter 5: a model as the judge.

Some qualities have no rule: is the answer helpful, is it polite, is it faithful to the source.
A second model can grade those, and it is useful, but it is a measuring instrument with its own
errors. So this chapter does three things around it: a strict reply format so that a garbled
reply is detected, a position swap so that a preference for the first answer cancels out, and a
calibration against human labels so that you know how far to trust it.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Literal

from evalkit.dataset import Case
from evalkit.metrics import Score
from evalkit.models import Model


@dataclass(frozen=True)
class Rubric:
    """What the judge grades, on a scale from 1 (worst) to `scale` (best)."""

    name: str
    criteria: str
    scale: int = 5


def build_judge_prompt(case: Case, output: str, rubric: Rubric) -> str:
    reference = f"Reference answer: {case.expected}\n" if case.expected else ""
    context = "".join(f"Source: {passage}\n" for passage in case.context)
    return (
        "You are grading an answer.\n"
        f"Criteria: {rubric.criteria}\n"
        f"Question: {case.input}\n"
        f"{context}{reference}"
        f"Answer to grade: {output}\n"
        "Reply with exactly two lines and nothing else:\n"
        f"SCORE: <an integer from 1 to {rubric.scale}>\n"
        "REASON: <one sentence>"
    )


@dataclass(frozen=True)
class Verdict:
    score: int | None
    reason: str
    raw: str


def parse_verdict(text: str, scale: int = 5) -> Verdict:
    """Read the judge's reply. A reply that breaks the format gives score None, never a guess."""
    match = re.search(r"^SCORE:\s*(\d+)\s*$", text, re.MULTILINE)
    reason = re.search(r"^REASON:\s*(.+)$", text, re.MULTILINE)
    score = int(match.group(1)) if match else None
    if score is not None and not 1 <= score <= scale:
        score = None
    return Verdict(score, reason.group(1).strip() if reason else "", text)


@dataclass(frozen=True)
class LLMJudge:
    """A metric that asks a model to grade the answer.

    With votes above 1 the judge is called several times and the median is used. That only
    helps when the model samples with some randomness; a cached or temperature-zero model
    repeats itself.
    """

    model: Model
    rubric: Rubric
    votes: int = 1

    @property
    def name(self) -> str:
        return f"judge_{self.rubric.name}"

    def score(self, case: Case, output: str) -> Score:
        prompt = build_judge_prompt(case, output, self.rubric)
        verdicts = [
            parse_verdict(self.model.complete(prompt).text, self.rubric.scale)
            for _ in range(max(1, self.votes))
        ]
        valid = [v for v in verdicts if v.score is not None]
        if not valid:
            return Score(0.0, "the judge reply could not be parsed")
        median = statistics.median(v.score for v in valid if v.score is not None)
        value = (median - 1) / (self.rubric.scale - 1)
        reason = valid[0].reason
        if len(valid) < len(verdicts):
            reason += f" ({len(verdicts) - len(valid)} of {len(verdicts)} replies unparseable)"
        return Score(value, reason)


@dataclass(frozen=True)
class PairwiseResult:
    winner: Literal["a", "b", "tie"]
    consistent: bool


def build_pairwise_prompt(case: Case, first: str, second: str, criteria: str) -> str:
    return (
        "You are comparing two answers.\n"
        f"Criteria: {criteria}\n"
        f"Question: {case.input}\n"
        f"Answer A: {first}\n"
        f"Answer B: {second}\n"
        "Reply with exactly one line: WINNER: A, WINNER: B or WINNER: TIE"
    )


def parse_winner(text: str) -> Literal["first", "second", "tie"] | None:
    match = re.search(r"^WINNER:\s*(A|B|TIE)\s*$", text, re.MULTILINE | re.IGNORECASE)
    if not match:
        return None
    return {"A": "first", "B": "second", "TIE": "tie"}[match.group(1).upper()]  # type: ignore[return-value]


def compare_pair(model: Model, case: Case, a: str, b: str, criteria: str) -> PairwiseResult:
    """Ask twice with the answers in both orders. Only a verdict that survives the swap counts.

    Judges tend to prefer whichever answer comes first. If the winner changes when the order
    changes, the preference came from the position and not from the answers, so the result is a
    tie and is marked inconsistent.
    """
    forward = parse_winner(model.complete(build_pairwise_prompt(case, a, b, criteria)).text)
    swapped = parse_winner(model.complete(build_pairwise_prompt(case, b, a, criteria)).text)
    # Translate both replies into "a", "b" or "tie".
    first = {"first": "a", "second": "b", "tie": "tie"}.get(forward or "")
    second = {"first": "b", "second": "a", "tie": "tie"}.get(swapped or "")
    if first is not None and first == second:
        return PairwiseResult(first, True)  # type: ignore[arg-type]
    return PairwiseResult("tie", False)


def agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """The share of items where two raters gave the same label."""
    if len(a) != len(b) or not a:
        raise ValueError("both label lists must have the same, non-zero length")
    return sum(1 for x, y in zip(a, b, strict=True) if x == y) / len(a)


def cohens_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Agreement beyond what chance would give. 1 is perfect, 0 is no better than chance.

    Plain agreement looks good when one label is common: a judge that always says "pass" agrees
    with humans 90% of the time on a test set that is 90% passes, and tells you nothing.
    """
    observed = agreement(a, b)
    count_a, count_b = Counter(a), Counter(b)
    n = len(a)
    expected = sum((count_a[label] / n) * (count_b[label] / n) for label in set(a) | set(b))
    if expected >= 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1 - expected)
