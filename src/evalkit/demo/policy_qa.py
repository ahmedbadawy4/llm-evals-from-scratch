"""Question answering over company policy text, used to show citation and retrieval checks.

grounded    answers with an exact quote from the source
misquoting  gives the same facts but alters the quote, a failure only a citation check sees
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from evalkit.dataset import Dataset
from evalkit.gate import Rule
from evalkit.judge import LLMJudge, Rubric
from evalkit.metrics import CitationQuotes, Contains
from evalkit.models import FunctionModel
from evalkit.retrieval import KeywordRetriever
from evalkit.suite import Suite

DATA = Path(__file__).with_name("policy_qa.jsonl")
CORPUS = Path(__file__).with_name("policy_corpus.json")
TEMPLATE = (
    "Answer using only the sources, and quote the source.\nQuestion: {input}\nSources:\n{context}\nAnswer:"
)
_STOP = {
    "the",
    "a",
    "an",
    "how",
    "many",
    "do",
    "i",
    "to",
    "of",
    "on",
    "which",
    "what",
    "is",
    "are",
    "can",
    "does",
    "get",
    "per",
    "for",
    "who",
    "when",
    "my",
    "you",
    "have",
    "long",
}


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - _STOP


def _best_passage(prompt: str) -> str:
    question = prompt.split("Question:", 1)[1].split("\n", 1)[0]
    passages: list[str] = re.findall(r"^\[\d+\] (.+)$", prompt, re.MULTILINE)
    return max(passages, key=lambda p: len(_words(question) & _words(p)))


def _grounded(prompt: str) -> str:
    return f'According to the policy: "{_best_passage(prompt).rstrip(".")}".'


def _misquoting(prompt: str) -> str:
    passage = _best_passage(prompt).rstrip(".")
    altered = "All " + passage.split(" ", 1)[1]  # same facts, but not what the source says
    return f'According to the policy: "{altered}".'


grounded = FunctionModel("grounded-qa", _grounded)
misquoting = FunctionModel("misquoting-qa", _misquoting)


def _fake_judge(prompt: str) -> str:
    """Grades 5 when the reference answer appears in the answer, else 2. A stand-in for a model."""
    reference = re.search(r"^Reference answer: (.+)$", prompt, re.MULTILINE)
    answer = re.search(r"^Answer to grade: (.+)$", prompt, re.MULTILINE)
    good = bool(reference and answer and reference.group(1).lower() in answer.group(1).lower())
    score, reason = (5, "matches the reference") if good else (2, "differs from the reference")
    return f"SCORE: {score}\nREASON: {reason}"


fake_judge = FunctionModel("fake-judge", _fake_judge)


def retriever() -> KeywordRetriever:
    return KeywordRetriever(json.loads(CORPUS.read_text(encoding="utf-8")))


def suite() -> Suite:
    judge = LLMJudge(fake_judge, Rubric("correct", "The answer states the fact in the reference answer."))
    return Suite(
        name="policy-qa",
        dataset=Dataset.from_jsonl(DATA, "policy-qa"),
        template=TEMPLATE,
        metrics=(Contains(), CitationQuotes(), judge),
        rules=(Rule("contains", min_score=0.9), Rule("citation_quotes", min_score=0.9)),
        primary_metric="contains",
    )
