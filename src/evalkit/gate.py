"""Chapter 7: scoring, comparing and the regression gate.

The runner of chapter 2 keeps raw outputs. This module scores them, compares two runs with the
statistics of chapter 6, and turns the comparison into a pass or a fail that a CI job can act on.
A gate that fails on every wobble is switched off within a week, so by default it fails only when
a drop is both larger than you allow and larger than the noise.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from evalkit.dataset import Dataset
from evalkit.metrics import Metric
from evalkit.runner import RunResult
from evalkit.stats import mean, paired_bootstrap


@dataclass(frozen=True)
class Scores:
    """Every metric score of one run, by case id."""

    model: str
    dataset_version: str
    values: dict[str, dict[str, float]]
    details: dict[str, dict[str, str]]
    errors: frozenset[str]

    def mean(self, metric: str) -> float:
        return mean(list(self.values[metric].values()))


def score_run(
    result: RunResult, dataset: Dataset, metrics: Sequence[Metric], *, check_version: bool = True
) -> Scores:
    """Score every record. A failed model call scores 0 on every metric and is listed in errors."""
    if check_version and result.dataset_version != dataset.version:
        raise ValueError(
            f"the run used dataset version {result.dataset_version} but the dataset is now "
            f"{dataset.version}; run again, or pass check_version=False to score anyway"
        )
    names = [m.name for m in metrics]
    if len(set(names)) != len(names):
        raise ValueError(f"metric names must be unique, got {names}")
    values: dict[str, dict[str, float]] = {name: {} for name in names}
    details: dict[str, dict[str, str]] = {name: {} for name in names}
    errors: set[str] = set()
    for record in result.records:
        case = dataset.get(record.case_id)
        for metric in metrics:
            if record.completion.error is not None:
                values[metric.name][case.id] = 0.0
                details[metric.name][case.id] = f"model call failed: {record.completion.error}"
                errors.add(case.id)
            else:
                score = metric.score(case, record.completion.text)
                values[metric.name][case.id] = score.value
                details[metric.name][case.id] = score.detail
    return Scores(result.model, result.dataset_version, values, details, frozenset(errors))


@dataclass(frozen=True)
class MetricComparison:
    metric: str
    n: int
    baseline_mean: float
    candidate_mean: float
    diff: float
    ci_low: float
    ci_high: float
    p_value: float

    @property
    def verdict(self) -> str:
        if self.ci_low > 0:
            return "better"
        if self.ci_high < 0:
            return "worse"
        return "no clear change"


@dataclass(frozen=True)
class Comparison:
    baseline_model: str
    candidate_model: str
    same_dataset: bool
    metrics: tuple[MetricComparison, ...]

    def get(self, metric: str) -> MetricComparison | None:
        return next((m for m in self.metrics if m.metric == metric), None)


def compare(
    baseline: Scores,
    candidate: Scores,
    *,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 0,
) -> Comparison:
    """Compare two runs case by case, on the cases and metrics that both have."""
    rows: list[MetricComparison] = []
    for metric in baseline.values:
        if metric not in candidate.values:
            continue
        shared = sorted(set(baseline.values[metric]) & set(candidate.values[metric]))
        if not shared:
            continue
        a = [baseline.values[metric][i] for i in shared]
        b = [candidate.values[metric][i] for i in shared]
        paired = paired_bootstrap(a, b, n_resamples=n_resamples, confidence=confidence, seed=seed)
        rows.append(
            MetricComparison(
                metric,
                len(shared),
                mean(a),
                mean(b),
                paired.mean_diff,
                paired.ci_low,
                paired.ci_high,
                paired.p_value,
            )
        )
    return Comparison(
        baseline.model,
        candidate.model,
        baseline.dataset_version == candidate.dataset_version,
        tuple(rows),
    )


@dataclass(frozen=True)
class Rule:
    """What must hold for one metric.

    min_score: the candidate average may not fall below this.
    max_regression: the average may drop by at most this much against the baseline.
    noise_aware: when true, a drop counts only if the confidence interval is entirely below zero.
    """

    metric: str
    min_score: float | None = None
    max_regression: float = 0.0
    noise_aware: bool = True


@dataclass(frozen=True)
class RuleResult:
    metric: str
    passed: bool
    message: str


@dataclass(frozen=True)
class GateResult:
    passed: bool
    results: tuple[RuleResult, ...]


def evaluate_gate(
    candidate: Scores, rules: Sequence[Rule], comparison: Comparison | None = None
) -> GateResult:
    """Check every rule. Without a comparison only the floors are checked."""
    results: list[RuleResult] = []
    if comparison is not None and not comparison.same_dataset:
        results.append(
            RuleResult(
                "dataset",
                False,
                "the two runs used different dataset versions; they cannot be compared",
            )
        )
    for rule in rules:
        if rule.metric not in candidate.values:
            results.append(RuleResult(rule.metric, False, "the metric was not scored"))
            continue
        current = candidate.mean(rule.metric)
        problems: list[str] = []
        if rule.min_score is not None and current < rule.min_score:
            problems.append(f"{current:.3f} is below the floor of {rule.min_score:.3f}")
        if comparison is None:
            message = "; ".join(problems) or f"{current:.3f}, no baseline to compare"
            results.append(RuleResult(rule.metric, not problems, message))
            continue
        row = comparison.get(rule.metric)
        if row is None:
            problems.append("the baseline has no scores for this metric")
            results.append(RuleResult(rule.metric, False, "; ".join(problems)))
            continue
        interval = f"{row.ci_low:+.3f} to {row.ci_high:+.3f}"
        note = f"{row.candidate_mean:.3f}, change {row.diff:+.3f}"
        if row.diff < -rule.max_regression:
            if row.ci_high < 0 or not rule.noise_aware:
                problems.append(
                    f"fell {-row.diff:.3f} from {row.baseline_mean:.3f} to {row.candidate_mean:.3f} "
                    f"(95% interval {interval}), allowed {rule.max_regression:.3f}"
                )
            else:
                note = f"dropped {-row.diff:.3f}, but the interval {interval} includes 0: noise"
        results.append(RuleResult(rule.metric, not problems, "; ".join(problems) or note))
    return GateResult(all(r.passed for r in results), tuple(results))
