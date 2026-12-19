"""A suite ties the pieces together: a dataset, a prompt, the metrics and the gate rules."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any

from evalkit.dataset import Dataset
from evalkit.gate import Rule
from evalkit.metrics import Metric


@dataclass(frozen=True)
class Suite:
    name: str
    dataset: Dataset
    template: str
    metrics: tuple[Metric, ...]
    rules: tuple[Rule, ...]
    primary_metric: str
    pass_threshold: float = 0.5


def load_object(spec: str) -> Any:
    """Import 'package.module:attribute'. A function is called with no arguments."""
    module_name, _, attribute = spec.partition(":")
    if not module_name or not attribute:
        raise ValueError(f"expected 'package.module:name', got {spec!r}")
    value = getattr(import_module(module_name), attribute)
    return value() if callable(value) else value
