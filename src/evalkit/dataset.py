"""Chapter 1: the eval case and the dataset.

An evaluation is only as good as its cases. This module keeps them in a plain, reviewable
format (one JSON object per line), checks them when they load, gives the dataset a version
that changes whenever a case changes, and splits cases into a dev set and a held-out test set
in a way that stays stable when you add more cases later.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SPLITS = ("dev", "test")
_FIELDS = {"id", "input", "expected", "context", "tags", "split", "metadata"}


class DatasetError(ValueError):
    """A case or a dataset file is not valid. The message says which one and why."""


def _str_list(value: Any, field_name: str, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise DatasetError(f"{where}: '{field_name}' must be a list of strings")
    return tuple(value)


@dataclass(frozen=True)
class Case:
    """One thing to test: an input, what a good answer looks like, and some labels."""

    id: str
    input: str
    expected: str | None = None
    context: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    split: str = "dev"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "input": self.input,
            "expected": self.expected,
            "context": list(self.context),
            "tags": list(self.tags),
            "split": self.split,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Any, where: str = "case") -> Case:
        if not isinstance(data, dict):
            raise DatasetError(f"{where}: a case must be a JSON object")
        unknown = set(data) - _FIELDS
        if unknown:
            raise DatasetError(f"{where}: unknown field(s) {sorted(unknown)}; allowed: {sorted(_FIELDS)}")
        case_id = data.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise DatasetError(f"{where}: 'id' must be a non-empty string")
        where = f"{where} (id={case_id!r})"
        text = data.get("input")
        if not isinstance(text, str) or not text.strip():
            raise DatasetError(f"{where}: 'input' must be a non-empty string")
        expected = data.get("expected")
        if expected is not None and not isinstance(expected, str):
            raise DatasetError(f"{where}: 'expected' must be a string or null")
        split = data.get("split", "dev")
        if split not in SPLITS:
            raise DatasetError(f"{where}: 'split' must be one of {SPLITS}, got {split!r}")
        metadata = data.get("metadata", {})
        if not isinstance(metadata, dict):
            raise DatasetError(f"{where}: 'metadata' must be an object")
        return cls(
            id=case_id,
            input=text,
            expected=expected,
            context=_str_list(data.get("context", []), "context", where),
            tags=_str_list(data.get("tags", []), "tags", where),
            split=split,
            metadata=metadata,
        )


@dataclass(frozen=True)
class Dataset:
    """A named, ordered collection of cases with unique ids."""

    name: str
    cases: tuple[Case, ...]

    def __post_init__(self) -> None:
        duplicates = [i for i, n in Counter(c.id for c in self.cases).items() if n > 1]
        if duplicates:
            raise DatasetError(f"dataset {self.name!r}: duplicate case ids {sorted(duplicates)}")

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self) -> Iterator[Case]:
        return iter(self.cases)

    @property
    def version(self) -> str:
        """A short hash of the content. Any change to any case changes it."""
        lines = sorted(json.dumps(c.to_dict(), sort_keys=True, ensure_ascii=False) for c in self.cases)
        return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:12]

    def get(self, case_id: str) -> Case:
        for case in self.cases:
            if case.id == case_id:
                return case
        raise KeyError(case_id)

    def select(self, *, split: str | None = None, tag: str | None = None) -> Dataset:
        cases = tuple(
            c for c in self.cases if (split is None or c.split == split) and (tag is None or tag in c.tags)
        )
        return Dataset(self.name, cases)

    def tag_counts(self) -> dict[str, int]:
        counts: Counter[str] = Counter(t for c in self.cases for t in c.tags)
        return dict(sorted(counts.items()))

    def to_jsonl(self, path: Path) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for case in self.cases:
                handle.write(json.dumps(case.to_dict(), ensure_ascii=False) + "\n")

    @classmethod
    def from_jsonl(cls, path: Path, name: str | None = None) -> Dataset:
        cases: list[Case] = []
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                where = f"{path.name} line {number}"
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as error:
                    raise DatasetError(f"{where}: not valid JSON ({error.msg})") from error
                cases.append(Case.from_dict(data, where))
        if not cases:
            raise DatasetError(f"{path.name}: the file has no cases")
        return cls(name or path.stem, tuple(cases))


def assign_split(case_id: str, test_fraction: float = 0.3, salt: str = "") -> str:
    """Pick 'dev' or 'test' from the case id alone.

    A random shuffle would move cases between the two sets whenever you add one. A hash of the
    id never moves an existing case, so the held-out set stays held out.
    """
    if not 0.0 <= test_fraction <= 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    digest = hashlib.sha256(f"{salt}:{case_id}".encode()).hexdigest()
    position = int(digest[:8], 16) / 0x100000000
    return "test" if position < test_fraction else "dev"


def with_splits(dataset: Dataset, test_fraction: float = 0.3, salt: str = "") -> Dataset:
    """Return the dataset with every case assigned by assign_split."""
    cases = tuple(dataclasses.replace(c, split=assign_split(c.id, test_fraction, salt)) for c in dataset)
    return Dataset(dataset.name, cases)
