"""Chapter 2, part 1: the model interface.

The harness never talks to a provider. It talks to anything with a name and a
`complete(prompt)` method that returns a Completion. A real SDK goes behind that interface in
a few lines, and so do the fakes that keep every test free, fast and repeatable.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


def count_tokens(text: str) -> int:
    """A rough token count: words. Real tokenizers differ, so use this only for relative sizes."""
    return len(text.split())


@dataclass(frozen=True)
class Completion:
    """What one model call returned and what it cost."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    error: str | None = None
    cached: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None


class Model(Protocol):
    @property
    def name(self) -> str: ...

    def complete(self, prompt: str) -> Completion: ...


@dataclass(frozen=True)
class PriceList:
    """Prices in US dollars per million tokens. You supply the numbers; none are built in."""

    input_per_mtok: float
    output_per_mtok: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1_000_000


class FunctionModel:
    """Wraps a plain function from prompt to text. The base of every fake in this repository."""

    def __init__(self, name: str, fn: Callable[[str], str], prices: PriceList | None = None) -> None:
        self.name = name
        self._fn = fn
        self._prices = prices

    def complete(self, prompt: str) -> Completion:
        text = self._fn(prompt)
        tokens_in, tokens_out = count_tokens(prompt), count_tokens(text)
        cost = self._prices.cost(tokens_in, tokens_out) if self._prices else 0.0
        return Completion(text, tokens_in, tokens_out, cost_usd=cost)


class FlakyModel:
    """Fails the first `failures` calls for each prompt, then behaves like the inner model.

    It exists to test retries without a network.
    """

    def __init__(self, inner: Model, failures: int = 1) -> None:
        self.name = inner.name
        self._inner = inner
        self._failures = failures
        self._calls: Counter[str] = Counter()
        self._lock = threading.Lock()

    def complete(self, prompt: str) -> Completion:
        with self._lock:
            self._calls[prompt] += 1
            attempt = self._calls[prompt]
        if attempt <= self._failures:
            raise ConnectionError("simulated provider failure")
        return self._inner.complete(prompt)
