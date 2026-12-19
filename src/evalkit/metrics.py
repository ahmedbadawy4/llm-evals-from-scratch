"""Chapter 3: deterministic metrics.

A metric turns one output into a score between 0 and 1 and says why. The metrics here use no
model at all, so they are cheap, repeatable and easy to trust. Use them wherever the answer can
be checked by a rule, and keep the model-based judge of chapter 5 for what rules cannot check.
"""

from __future__ import annotations

import json
import math
import re
import string
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from evalkit.dataset import Case


class MetricError(ValueError):
    """The case does not have what the metric needs, for example no expected value."""


@dataclass(frozen=True)
class Score:
    value: float
    detail: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= self.value <= 1.0:
            raise ValueError(f"a score must be between 0 and 1, got {self.value}")


class Metric(Protocol):
    @property
    def name(self) -> str: ...

    def score(self, case: Case, output: str) -> Score: ...


_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCTUATION = str.maketrans("", "", string.punctuation)


def normalize(text: str) -> str:
    """Lowercase, drop punctuation and articles, collapse spaces. The usual question-answering rule."""
    text = text.lower().translate(_PUNCTUATION)
    return " ".join(_ARTICLES.sub(" ", text).split())


def _expected(case: Case, metric: str) -> str:
    if case.expected is None:
        raise MetricError(f"case {case.id!r} has no 'expected' value, which {metric} needs")
    return case.expected


@dataclass(frozen=True)
class ExactMatch:
    """1 when the output equals the expected text after normalization, else 0."""

    normalize_text: bool = True
    name: str = "exact_match"

    def score(self, case: Case, output: str) -> Score:
        expected = _expected(case, self.name)
        a, b = (normalize(output), normalize(expected)) if self.normalize_text else (output, expected)
        if a == b:
            return Score(1.0)
        return Score(0.0, f"expected {expected!r}, got {output.strip()[:60]!r}")


@dataclass(frozen=True)
class TokenF1:
    """The overlap between the words of the output and the expected text.

    F1 is the harmonic mean of precision (how much of the output is right) and recall (how much
    of the expected text is present), so both a rambling answer and a too-short one lose points.
    """

    name: str = "token_f1"

    def score(self, case: Case, output: str) -> Score:
        expected = normalize(_expected(case, self.name)).split()
        got = normalize(output).split()
        if not expected or not got:
            return Score(1.0 if expected == got else 0.0, "empty answer" if not got else "")
        common = sum((Counter(expected) & Counter(got)).values())
        if common == 0:
            return Score(0.0, "no words in common")
        precision, recall = common / len(got), common / len(expected)
        return Score(2 * precision * recall / (precision + recall))


@dataclass(frozen=True)
class Contains:
    """The share of required phrases that appear in the output.

    The phrases come from the constructor, or from the expected text when none are given.
    """

    phrases: tuple[str, ...] = ()
    name: str = "contains"

    def score(self, case: Case, output: str) -> Score:
        phrases = self.phrases or (_expected(case, self.name),)
        text = normalize(output)
        missing = [p for p in phrases if normalize(p) not in text]
        found = len(phrases) - len(missing)
        return Score(found / len(phrases), f"missing {missing}" if missing else "")


@dataclass(frozen=True)
class RegexMatch:
    """1 when the pattern is found anywhere in the output."""

    pattern: str
    flags: int = re.IGNORECASE
    name: str = "regex"

    def score(self, case: Case, output: str) -> Score:
        if re.search(self.pattern, output, self.flags):
            return Score(1.0)
        return Score(0.0, f"pattern {self.pattern!r} not found")


@dataclass(frozen=True)
class JsonValid:
    """1 when the whole output is a JSON object that has every required key."""

    required_keys: tuple[str, ...] = ()
    name: str = "json_valid"

    def score(self, case: Case, output: str) -> Score:
        try:
            data = json.loads(output)
        except json.JSONDecodeError as error:
            return Score(0.0, f"not JSON: {error.msg}")
        if not isinstance(data, dict):
            return Score(0.0, "JSON but not an object")
        missing = [k for k in self.required_keys if k not in data]
        return Score(0.0, f"missing keys {missing}") if missing else Score(1.0)


_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


@dataclass(frozen=True)
class NumericClose:
    """1 when the last number in the output is within a tolerance of the expected number."""

    rel_tol: float = 0.01
    abs_tol: float = 0.0
    name: str = "numeric_close"

    def score(self, case: Case, output: str) -> Score:
        expected = float(_expected(case, self.name).replace(",", ""))
        numbers = _NUMBER.findall(output)
        if not numbers:
            return Score(0.0, "no number in the answer")
        got = float(numbers[-1].replace(",", "").rstrip("."))
        if math.isclose(got, expected, rel_tol=self.rel_tol, abs_tol=self.abs_tol):
            return Score(1.0)
        return Score(0.0, f"expected about {expected}, got {got}")


_QUOTE = re.compile(r"[\"\u201c]([^\"\u201d]{8,})[\"\u201d]")


@dataclass(frozen=True)
class CitationQuotes:
    """The share of quoted passages in the answer that really appear in the source text.

    A model that cites a source can invent the quote. This check is a rule, not a model: every
    quoted span must be found, word for word, in the case context. It catches fabricated
    evidence, though not a real quote used to support the wrong claim.
    """

    require_quote: bool = True
    name: str = "citation_quotes"

    def score(self, case: Case, output: str) -> Score:
        quotes = _QUOTE.findall(output)
        if not quotes:
            if self.require_quote:
                return Score(0.0, "no quoted evidence in the answer")
            return Score(1.0)
        source = normalize(" ".join(case.context))
        invented = [q for q in quotes if normalize(q) not in source]
        verified = len(quotes) - len(invented)
        detail = f"quote not in the source: {invented[0][:50]!r}" if invented else ""
        return Score(verified / len(quotes), detail)


@dataclass(frozen=True)
class LengthBudget:
    """1 when the answer fits the word budget, less as it grows past it."""

    max_words: int
    name: str = "length_budget"

    def score(self, case: Case, output: str) -> Score:
        words = len(output.split())
        if words <= self.max_words:
            return Score(1.0)
        return Score(self.max_words / words, f"{words} words, budget {self.max_words}")
