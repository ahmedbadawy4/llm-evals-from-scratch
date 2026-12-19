"""A support-ticket classifier, used to show a regression being caught.

Three keyword classifiers stand in for three versions of a prompt or a model:
  baseline   the current version
  candidate  a "prompt change" that quietly loses the password and feature-request rules
  tweaked    the baseline plus one extra keyword, a tiny improvement
"""

from __future__ import annotations

from pathlib import Path

from evalkit.dataset import Dataset
from evalkit.gate import Rule
from evalkit.metrics import ExactMatch, LengthBudget
from evalkit.models import FunctionModel, PriceList
from evalkit.suite import Suite

DATA = Path(__file__).with_name("triage.jsonl")
TEMPLATE = "Classify the support ticket as billing, bug, account or feature.\nTicket: {input}\nLabel:"
# An example price so that the cost lines in the report show numbers. It is not a real provider's price.
EXAMPLE_PRICE = PriceList(input_per_mtok=1.0, output_per_mtok=2.0)

_BASE_RULES: dict[str, tuple[str, ...]] = {
    "billing": ("invoice", "charged", "refund", "payment", "price", "billing"),
    "bug": ("error", "crash", "broken", "fails", "not working", "bug"),
    "account": ("password", "login", "log in", "account", "email address"),
    "feature": ("would be great", "please add", "feature", "support for", "wish"),
}


def _classifier(rules: dict[str, tuple[str, ...]]) -> FunctionModel:
    def answer(prompt: str) -> str:
        ticket = prompt.split("Ticket:", 1)[1].split("\n", 1)[0].lower()
        for label, words in rules.items():
            if any(word in ticket for word in words):
                return label
        return "bug"  # the fallback of the toy classifier

    return FunctionModel("keyword", answer, EXAMPLE_PRICE)


def _named(model: FunctionModel, name: str) -> FunctionModel:
    model.name = name
    return model


baseline = _named(_classifier(_BASE_RULES), "keyword-v1")
candidate = _named(
    _classifier(
        {
            **_BASE_RULES,
            "account": ("account", "email address"),
            "feature": ("feature", "support for", "wish"),
        }
    ),
    "keyword-v2",
)
tweaked = _named(
    _classifier({**_BASE_RULES, "billing": (*_BASE_RULES["billing"], "receipt")}), "keyword-v1.1"
)


def suite() -> Suite:
    return Suite(
        name="support-triage",
        dataset=Dataset.from_jsonl(DATA, "support-triage"),
        template=TEMPLATE,
        metrics=(ExactMatch(), LengthBudget(max_words=1)),
        rules=(
            Rule("exact_match", min_score=0.8, max_regression=0.02),
            Rule("length_budget", min_score=1.0),
        ),
        primary_metric="exact_match",
    )
