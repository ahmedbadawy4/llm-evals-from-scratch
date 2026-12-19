"""Chapter 9: test-set hygiene.

A perfect score on a bad test set is worth nothing. These checks look for the ways a set goes
wrong: the same question twice, a dev case that reappears in the held-out set, cases the model
has already seen in training or in the prompt, missing or lopsided labels, and a dataset that
changed without anyone noticing.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from evalkit.dataset import Dataset
from evalkit.metrics import normalize


def _shingles(text: str, n: int) -> set[tuple[str, ...]]:
    words = normalize(text).split()
    if len(words) <= n:
        return {tuple(words)}
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    """The size of the overlap divided by the size of the union. 1 means the same text."""
    union = a | b
    return len(a & b) / len(union) if union else 1.0


@dataclass(frozen=True)
class NearDuplicate:
    id_a: str
    id_b: str
    similarity: float


def find_duplicates(dataset: Dataset, threshold: float = 0.8, n: int = 3) -> list[NearDuplicate]:
    """Pairs of cases whose inputs are the same, or almost, after normalization."""
    cases = list(dataset)
    shingles = [_shingles(c.input, n) for c in cases]
    found: list[NearDuplicate] = []
    for i in range(len(cases)):
        for j in range(i + 1, len(cases)):
            similarity = jaccard(shingles[i], shingles[j])
            if similarity >= threshold:
                found.append(NearDuplicate(cases[i].id, cases[j].id, similarity))
    return found


def split_leakage(dataset: Dataset, threshold: float = 0.8, n: int = 3) -> list[NearDuplicate]:
    """Duplicates that sit in different splits. If you tune on dev, a copy in test is no longer held out."""
    split = {c.id: c.split for c in dataset}
    return [d for d in find_duplicates(dataset, threshold, n) if split[d.id_a] != split[d.id_b]]


def contamination(
    dataset: Dataset, corpus: Iterable[str], n: int = 6, threshold: float = 0.5
) -> dict[str, float]:
    """Cases whose input mostly appears word for word in a reference corpus.

    The corpus can be your few-shot examples, a fine-tuning set or a public benchmark. A model
    that has seen the question may answer it from memory, which tests recall and not skill.
    The result maps a case id to the share of its n-grams found in the corpus.
    """
    seen: set[tuple[str, ...]] = set()
    for text in corpus:
        seen |= _shingles(text, n)
    flagged: dict[str, float] = {}
    for case in dataset:
        grams = _shingles(case.input, n)
        overlap = len(grams & seen) / len(grams)
        if overlap >= threshold:
            flagged[case.id] = overlap
    return flagged


@dataclass(frozen=True)
class LabelAudit:
    missing_expected: list[str]
    distinct_labels: int
    label_counts: dict[str, int]
    imbalance_ratio: float | None
    untagged: list[str]
    tag_counts: dict[str, int]


def label_audit(dataset: Dataset) -> LabelAudit:
    """Missing answers, the label balance and untagged cases.

    For a classification set the imbalance ratio is the most common label divided by the
    rarest. A high ratio means an average score can look good while a small class fails.
    """
    labels = Counter(c.expected for c in dataset if c.expected is not None)
    ratio = max(labels.values()) / min(labels.values()) if len(labels) > 1 else None
    return LabelAudit(
        missing_expected=[c.id for c in dataset if c.expected is None],
        distinct_labels=len(labels),
        label_counts=dict(sorted(labels.items())),
        imbalance_ratio=ratio,
        untagged=[c.id for c in dataset if not c.tags],
        tag_counts=dataset.tag_counts(),
    )


@dataclass(frozen=True)
class DatasetDiff:
    added: list[str]
    removed: list[str]
    changed: list[str]

    @property
    def same(self) -> bool:
        return not (self.added or self.removed or self.changed)


def diff_datasets(old: Dataset, new: Dataset) -> DatasetDiff:
    """What changed between two versions of a dataset, by case id."""
    old_by_id = {c.id: c for c in old}
    new_by_id = {c.id: c for c in new}
    return DatasetDiff(
        added=sorted(set(new_by_id) - set(old_by_id)),
        removed=sorted(set(old_by_id) - set(new_by_id)),
        changed=sorted(i for i in set(old_by_id) & set(new_by_id) if old_by_id[i] != new_by_id[i]),
    )
