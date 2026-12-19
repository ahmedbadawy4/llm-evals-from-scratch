import pytest

from evalkit.stats import (
    bootstrap_ci,
    mean,
    min_detectable_difference,
    paired_bootstrap,
    paired_permutation_p,
    percentile,
    required_sample_size,
    stdev,
    wilson_interval,
)


def test_basic_summaries() -> None:
    assert mean([1, 2, 3]) == 2
    assert stdev([2, 4, 4, 4, 5, 5, 7, 9]) == pytest.approx(2.138, abs=1e-3)
    assert stdev([5]) == 0.0
    with pytest.raises(ValueError, match="no values"):
        mean([])


def test_percentile_interpolates() -> None:
    values = [5, 1, 3, 2, 4]
    assert percentile(values, 0) == 1
    assert percentile(values, 50) == 3
    assert percentile(values, 25) == 2
    assert percentile(values, 100) == 5
    assert percentile([10, 20], 50) == 15
    with pytest.raises(ValueError, match="between 0 and 100"):
        percentile(values, 101)


def test_bootstrap_interval_contains_the_mean_and_is_repeatable() -> None:
    values = [0.0, 1.0] * 20
    low, high = bootstrap_ci(values, seed=1)
    assert low < mean(values) < high
    assert (low, high) == bootstrap_ci(values, seed=1)


def test_more_cases_give_a_narrower_interval() -> None:
    small = bootstrap_ci([0.0, 1.0] * 10, seed=0)
    large = bootstrap_ci([0.0, 1.0] * 200, seed=0)
    assert (large[1] - large[0]) < (small[1] - small[0])


def test_wilson_interval_known_value() -> None:
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3) and high == pytest.approx(0.7634, abs=1e-3)
    low, high = wilson_interval(10, 10)
    assert high == 1.0 and low > 0.6
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_identical_systems_show_no_difference() -> None:
    scores = [1.0, 0.0, 1.0, 1.0] * 5
    result = paired_bootstrap(scores, scores)
    assert (result.mean_diff, result.ci_low, result.ci_high, result.p_value) == (0.0, 0.0, 0.0, 1.0)


def test_a_clear_improvement_is_significant() -> None:
    result = paired_bootstrap([0.0] * 20, [1.0] * 20)
    assert result.mean_diff == 1.0 and result.ci_low > 0 and result.p_value < 0.01


def test_balanced_noise_is_not_significant() -> None:
    baseline = [1.0, 0.0] * 10
    candidate = [0.0, 1.0] * 10
    result = paired_bootstrap(baseline, candidate)
    assert result.mean_diff == 0.0 and result.ci_low < 0 < result.ci_high and result.p_value > 0.5


def test_pairing_beats_ignoring_the_pairs() -> None:
    # Cases differ a lot in difficulty. The candidate is always 0.05 better.
    baseline = [0.1, 0.9, 0.3, 0.7, 0.5, 0.2, 0.8, 0.4, 0.6, 0.35]
    candidate = [b + 0.05 for b in baseline]
    paired = paired_bootstrap(baseline, candidate)
    unpaired_low, unpaired_high = bootstrap_ci(candidate)
    assert paired.ci_low > 0
    assert unpaired_low < mean(baseline) < unpaired_high


def test_permutation_p_value_edge_cases() -> None:
    assert paired_permutation_p([0.0, 0.0]) == 1.0
    with pytest.raises(ValueError):
        paired_permutation_p([])


def test_paired_inputs_must_match() -> None:
    with pytest.raises(ValueError, match="same, non-zero length"):
        paired_bootstrap([1.0], [1.0, 0.0])


def test_power_calculations_agree_with_each_other() -> None:
    effect = min_detectable_difference(100, 0.3)
    assert effect == pytest.approx(0.084, abs=1e-3)
    assert abs(required_sample_size(effect, 0.3) - 100) <= 1
    assert required_sample_size(0.05, 0.3) > required_sample_size(0.1, 0.3)
    with pytest.raises(ValueError):
        required_sample_size(0.0, 0.3)
    with pytest.raises(ValueError):
        min_detectable_difference(0, 0.3)
