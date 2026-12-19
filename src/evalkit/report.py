"""Chapter 8: reports, slices, latency and cost.

A single average hides the story. This module shows where the failures are (by tag), how they
group (by reason), what a call costs and how long it takes, and renders it as Markdown that can
go into a pull request comment or a CI summary.
"""

from __future__ import annotations

from dataclasses import dataclass

from evalkit.dataset import Dataset
from evalkit.gate import Comparison, GateResult, Scores
from evalkit.runner import RunResult
from evalkit.stats import bootstrap_ci, mean, percentile


def latency_percentiles(result: RunResult) -> dict[str, float]:
    """p50, p95 and max of the calls that were really made. Cache hits have no latency."""
    values = [
        r.completion.latency_s
        for r in result.records
        if r.completion.ok and not r.completion.cached and r.completion.latency_s > 0
    ]
    if not values:
        return {}
    return {"p50": percentile(values, 50), "p95": percentile(values, 95), "max": max(values)}


@dataclass(frozen=True)
class CostSummary:
    total_usd: float
    calls: int
    cached_calls: int
    input_tokens: int
    output_tokens: int
    correct: int
    cost_per_correct_usd: float | None


def cost_summary(result: RunResult, scores: Scores, metric: str, threshold: float = 0.5) -> CostSummary:
    """What the run cost, and what each correct answer cost.

    Cost per correct answer is the number to compare between models. A cheap model that is
    wrong half the time can cost more per correct answer than an expensive one that is right.
    """
    spent = sum(r.completion.cost_usd for r in result.records if not r.completion.cached)
    correct = sum(1 for v in scores.values[metric].values() if v >= threshold)
    return CostSummary(
        total_usd=spent,
        calls=len(result.records),
        cached_calls=sum(1 for r in result.records if r.completion.cached),
        input_tokens=sum(r.completion.input_tokens for r in result.records),
        output_tokens=sum(r.completion.output_tokens for r in result.records),
        correct=correct,
        cost_per_correct_usd=spent / correct if correct and spent else None,
    )


def slice_breakdown(dataset: Dataset, scores: Scores, metric: str) -> dict[str, tuple[int, float]]:
    """Average score per tag: (number of cases, mean). A tag with a low mean is where to look."""
    groups: dict[str, list[float]] = {}
    for case in dataset:
        value = scores.values[metric].get(case.id)
        if value is None:
            continue
        for tag in case.tags:
            groups.setdefault(tag, []).append(value)
    return {tag: (len(v), mean(v)) for tag, v in sorted(groups.items())}


def worst_cases(scores: Scores, metric: str, n: int = 5) -> list[tuple[str, float, str]]:
    """The n lowest-scoring cases with their reasons, lowest first."""
    ranked = sorted(scores.values[metric].items(), key=lambda item: (item[1], item[0]))
    return [(case_id, value, scores.details[metric].get(case_id, "")) for case_id, value in ranked[:n]]


def cluster_failures(scores: Scores, metric: str, threshold: float = 1.0) -> dict[str, list[str]]:
    """Group the cases that scored below the threshold by the start of their reason.

    Fifty failures are hard to read; three kinds of failure are not.
    """
    clusters: dict[str, list[str]] = {}
    for case_id, value in scores.values[metric].items():
        if value < threshold:
            detail = scores.details[metric].get(case_id, "")
            key = detail.split(":")[0].split(",")[0].strip()[:40] or "no reason given"
            clusters.setdefault(key, []).append(case_id)
    return dict(sorted(clusters.items(), key=lambda item: (-len(item[1]), item[0])))


def render_markdown(
    result: RunResult,
    dataset: Dataset,
    scores: Scores,
    comparison: Comparison | None = None,
    gate: GateResult | None = None,
    *,
    primary: str | None = None,
    pass_threshold: float = 0.5,
) -> str:
    primary = primary or next(iter(scores.values))
    lines = [
        "# Evaluation report",
        "",
        "| | |",
        "|---|---|",
        f"| Model | {result.model} |",
        f"| Dataset | {dataset.name} (version {dataset.version}, {len(dataset)} cases) |",
        f"| Model errors | {len(scores.errors)} |",
        "",
        "## Scores",
        "",
        "| Metric | Mean | 95% interval |",
        "|---|---|---|",
    ]
    for metric, by_case in scores.values.items():
        low, high = bootstrap_ci(list(by_case.values()))
        lines.append(f"| {metric} | {scores.mean(metric):.3f} | {low:.3f} to {high:.3f} |")

    slices = slice_breakdown(dataset, scores, primary)
    if slices:
        lines += ["", f"## By tag ({primary})", "", "| Tag | Cases | Mean |", "|---|---|---|"]
        lines += [f"| {tag} | {n} | {value:.3f} |" for tag, (n, value) in slices.items()]

    cost = cost_summary(result, scores, primary, pass_threshold)
    latency = latency_percentiles(result)
    lines += ["", "## Latency and cost", ""]
    if latency:
        lines.append(
            f"- Latency: p50 {latency['p50'] * 1000:.3f} ms, p95 {latency['p95'] * 1000:.3f} ms, "
            f"max {latency['max'] * 1000:.3f} ms"
        )
    lines.append(f"- Calls: {cost.calls} ({cost.cached_calls} from the cache)")
    lines.append(f"- Tokens: {cost.input_tokens} in, {cost.output_tokens} out (word counts)")
    per = f"{cost.cost_per_correct_usd:.6f}" if cost.cost_per_correct_usd is not None else "n/a"
    lines.append(
        f"- Cost: ${cost.total_usd:.6f} in total, ${per} per correct answer ({cost.correct} correct)"
    )

    clusters = cluster_failures(scores, primary)
    if clusters:
        lines += ["", f"## Failures ({primary})", ""]
        lines += [
            f"- {reason}: {len(ids)} ({', '.join(ids[:5])}{'...' if len(ids) > 5 else ''})"
            for reason, ids in clusters.items()
        ]

    if comparison is not None:
        lines += [
            "",
            f"## Against the baseline ({comparison.baseline_model})",
            "",
            "| Metric | Baseline | Candidate | Change | 95% interval | Verdict |",
            "|---|---|---|---|---|---|",
        ]
        for row in comparison.metrics:
            lines.append(
                f"| {row.metric} | {row.baseline_mean:.3f} | {row.candidate_mean:.3f} | {row.diff:+.3f} "
                f"| {row.ci_low:+.3f} to {row.ci_high:+.3f} | {row.verdict} |"
            )

    if gate is not None:
        lines += ["", f"## Gate: {'PASSED' if gate.passed else 'FAILED'}", ""]
        lines += [f"- {'pass' if r.passed else 'FAIL'} {r.metric}: {r.message}" for r in gate.results]
    return "\n".join(lines) + "\n"
