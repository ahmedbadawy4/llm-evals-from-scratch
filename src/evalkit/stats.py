"""Chapter 6: is the difference real?

A model scores 78% on one run and 81% on the next. Did it get better, or did the cases and the
sampling move a little? Every number the harness reports should come with an answer to that.
Everything here is built on the standard library: resampling does the work that formulas do in a
statistics textbook, and it makes no assumption about the shape of the scores.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of no values")
    return sum(values) / len(values)


def stdev(values: Sequence[float]) -> float:
    """The sample standard deviation (n - 1). Zero for fewer than two values."""
    return statistics.stdev(values) if len(values) >= 2 else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    """The q-th percentile (0 to 100) with linear interpolation between neighbours."""
    if not values:
        raise ValueError("percentile of no values")
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """A confidence interval for the mean, found by resampling the cases with replacement.

    Draw as many cases as you have, with replacement, many times. The spread of the means of
    those draws shows how much the average depends on which cases happened to be in the set.
    """
    if not values:
        raise ValueError("bootstrap of no values")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(mean(rng.choices(values, k=n)) for _ in range(n_resamples))
    tail = (1 - confidence) / 2
    return means[int(tail * (n_resamples - 1))], means[int((1 - tail) * (n_resamples - 1))]


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """A confidence interval for a pass rate, sound for small n and for rates near 0 or 1."""
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("need 0 <= successes <= n and n > 0")
    z = statistics.NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def paired_permutation_p(diffs: Sequence[float], *, n_resamples: int = 5000, seed: int = 0) -> float:
    """The p-value of 'the two systems are the same', from random sign flips.

    If the systems were the same, each per-case difference was as likely to be positive as
    negative. Flip the signs at random, and count how often the average difference gets as large
    as the one observed.
    """
    if not diffs:
        raise ValueError("no differences")
    observed = abs(mean(diffs))
    if observed == 0.0:
        return 1.0
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_resamples):
        flipped = mean([d if rng.random() < 0.5 else -d for d in diffs])
        if abs(flipped) >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (n_resamples + 1)


@dataclass(frozen=True)
class PairedResult:
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value: float


def paired_bootstrap(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> PairedResult:
    """Compare two systems on the same cases. The difference is candidate minus baseline.

    Pairing matters. Both systems face the same hard cases, so the difference per case cancels
    most of the case-to-case noise, and a smaller real change becomes visible.
    """
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("both score lists must have the same, non-zero length")
    diffs = [c - b for b, c in zip(baseline, candidate, strict=True)]
    low, high = bootstrap_ci(diffs, n_resamples=n_resamples, confidence=confidence, seed=seed)
    return PairedResult(mean(diffs), low, high, paired_permutation_p(diffs, seed=seed))


def min_detectable_difference(n: int, sd_diff: float, *, alpha: float = 0.05, power: float = 0.8) -> float:
    """The smallest average improvement that n cases can reliably show.

    sd_diff is the standard deviation of the per-case differences between the two systems.
    Below this size a real improvement is likely to be lost in the noise.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    normal = statistics.NormalDist()
    z = normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)
    return z * sd_diff / math.sqrt(n)


def required_sample_size(effect: float, sd_diff: float, *, alpha: float = 0.05, power: float = 0.8) -> int:
    """How many cases you need to show an average improvement of `effect`."""
    if effect <= 0:
        raise ValueError("effect must be positive")
    normal = statistics.NormalDist()
    z = normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)
    return math.ceil((z * sd_diff / effect) ** 2)
