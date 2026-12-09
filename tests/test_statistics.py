"""The general statistical primitives: family dispatch and the between-group tests. Nothing here knows
about games or moves."""

from __future__ import annotations

import pytest

from plybench.analysis.statistics.bundle import bundle_for_family
from plybench.analysis.statistics.comparison import compare_for_family, mean_difference_test, two_proportion_test
from plybench.analysis.statistics.distribution import Distribution
from plybench.common.enums import CIFamily


# --- between-group tests ---------------------------------------------------------------------
def test_two_proportion_test_separates_and_signs_the_difference():
    # 80% vs 20% over 10 each: a real, significant gap, and A - B is positive
    high, low = Distribution([1] * 8 + [0] * 2), Distribution([1] * 2 + [0] * 8)
    comp = two_proportion_test(high, low)
    assert comp.test == "two_proportion_z"
    assert comp.difference == pytest.approx(0.6)
    assert comp.p_value is not None and comp.significant
    assert comp.interval is not None and comp.difference is not None
    assert comp.interval.lower < comp.difference < comp.interval.upper


def test_two_proportion_test_identical_groups_are_not_significant():
    same = two_proportion_test(Distribution([1, 0, 1, 0]), Distribution([1, 0, 1, 0]))
    assert same.difference == 0.0 and not same.significant
    assert same.p_value is not None and same.p_value > 0.99


def test_two_proportion_test_gracefully_handles_empty_and_degenerate_groups():
    empty = two_proportion_test(Distribution([1, 0]), Distribution())
    assert empty.difference is None and empty.p_value is None and empty.se is None and not empty.significant
    assert empty.n_a == 2 and empty.n_b == 0

    # no variance in either group -> pooled SE is zero -> undefined test statistic, but a CI still exists
    flat = two_proportion_test(Distribution([1, 1]), Distribution([1, 1]))
    assert flat.difference == 0.0 and flat.interval is not None and flat.p_value is None


def test_mean_difference_test_separates_and_needs_two_per_group():
    comp = mean_difference_test(Distribution([10.0, 11.0, 12.0, 13.0]), Distribution([1.0, 2.0, 3.0, 4.0]))
    assert comp.test == "welch_t"
    assert comp.difference is not None and comp.difference > 0 and comp.significant

    tiny = mean_difference_test(Distribution([1.0]), Distribution([2.0, 3.0]))
    assert tiny.difference is None and tiny.p_value is None and tiny.se is None and not tiny.significant


def test_mean_difference_test_zero_variance_is_a_point_with_no_p_value():
    comp = mean_difference_test(Distribution([5.0, 5.0, 5.0]), Distribution([5.0, 5.0, 5.0]))
    assert comp.difference == 0.0 and comp.p_value is None and not comp.significant
    assert comp.interval is not None and comp.interval.unwrap() == (0.0, 0.0, 0.0)


def test_comparison_carries_the_unpooled_se_behind_its_interval():
    # the SE the CI was built from, so callers combining differences never recompute it
    a, b = Distribution([10.0, 11.0, 12.0, 13.0]), Distribution([1.0, 2.0, 3.0, 4.0])
    comp = mean_difference_test(a, b)
    assert comp.se == pytest.approx((a.std(ddof=1) ** 2 / a.n + b.std(ddof=1) ** 2 / b.n) ** 0.5)
    # the interval is the one that SE built: centred on the difference, t_crit wide on either side
    assert comp.interval is not None and comp.interval.value == pytest.approx(comp.difference)
    half_width = (comp.interval.upper - comp.interval.lower) / 2
    assert comp.se is not None
    assert half_width == pytest.approx(2.4469 * comp.se, rel=1e-3)  # df ~= 6 at n=4 per group

    ratio = two_proportion_test(Distribution([1] * 8 + [0] * 2), Distribution([1] * 2 + [0] * 8))
    assert ratio.se == pytest.approx(((0.8 * 0.2 / 10) + (0.2 * 0.8 / 10)) ** 0.5)


def test_family_dispatch_selects_the_right_intervals_and_test():
    ratio = bundle_for_family(CIFamily.RATIO, Distribution([1, 0, 1, 1]))
    assert ratio.wilson is not None and ratio.sem is None
    mean = bundle_for_family(CIFamily.MEAN, Distribution([1.0, 2.0, 3.0]))
    assert mean.sem is not None and mean.t is not None and mean.wilson is None

    assert compare_for_family(CIFamily.RATIO, Distribution([1, 1, 0]), Distribution([0, 0, 1])).test == "two_proportion_z"
    assert compare_for_family(CIFamily.MEAN, Distribution([1.0, 2.0, 3.0]), Distribution([4.0, 5.0, 6.0])).test == "welch_t"


# --- counts, percentile bootstrap, categorical samples ---------------------------------------
def test_wilson_counts_matches_the_distribution_form():
    from plybench.analysis.statistics.intervals import wilson_ci, wilson_counts_ci

    assert wilson_counts_ci(7, 20).unwrap() == wilson_ci(Distribution([1] * 7 + [0] * 13)).unwrap()
    assert wilson_counts_ci(0, 0).unwrap() == (0.0, 0.0, 0.0)


def test_percentile_bootstrap_follows_the_callers_generator():
    import numpy as np

    from plybench.analysis.statistics.intervals import percentile_bootstrap_ci

    values = [0.1, 0.5, 0.9, 0.3, 0.7]
    first = percentile_bootstrap_ci(values, np.random.default_rng(3))
    again = percentile_bootstrap_ci(values, np.random.default_rng(3))
    assert first.unwrap() == again.unwrap()
    assert first.value == pytest.approx(0.5) and first.lower < 0.5 < first.upper
    # the tails are exactly the 2.5th and 97.5th percentiles of the resampled means
    means = np.random.default_rng(3).choice(np.array(values), size=(2000, 5), replace=True).mean(axis=1)
    assert (first.lower, first.upper) == (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def test_entropy_and_total_variation():
    from collections import Counter

    import numpy as np

    from plybench.analysis.statistics.categorical import entropy_bits, total_variation

    assert entropy_bits(Counter("abcd")) == pytest.approx(2.0)
    assert entropy_bits(Counter()) == 0.0 and entropy_bits(Counter("aaaa")) == 0.0
    assert total_variation(np.array([0, 0, 1]), np.array([0, 0, 1]), 2) == 0.0
    assert total_variation(np.array([0, 0]), np.array([1, 1]), 2) == 1.0


def test_compare_samples_separates_different_samples_and_is_seeded():
    from plybench.analysis.statistics.categorical import compare_samples

    same = compare_samples(["a", "b"] * 20, ["b", "a"] * 20)
    apart = compare_samples(["a"] * 30 + ["b"] * 10, ["b"] * 30 + ["a"] * 10)
    assert same.interval.value == 0.0 and same.p_value > 0.5
    assert apart.interval.value == pytest.approx(0.5) and apart.p_value < 0.01
    assert apart.interval.lower <= 0.5 <= apart.interval.upper
    assert compare_samples(["a", "b", "b"], ["a", "a", "c"]).to_dict() == compare_samples(["a", "b", "b"], ["a", "a", "c"]).to_dict()


# --- paired comparisons ----------------------------------------------------------------------
def test_paired_t_matches_scipy():
    import numpy as np
    from scipy import stats

    from plybench.analysis.statistics.paired import paired_comparison

    a, b = [0.9, 0.8, 1.0, 0.7, 0.95, 0.6], [0.1, 0.3, 0.0, 0.2, 0.4, 0.5]
    comp = paired_comparison(a, b)
    diffs = np.array(a) - np.array(b)
    assert comp.difference == pytest.approx(float(diffs.mean())) and comp.n == 6
    assert comp.t_p == pytest.approx(float(stats.ttest_rel(a, b).pvalue))
    low, high = stats.t.interval(0.95, 5, loc=diffs.mean(), scale=stats.sem(diffs))
    assert (comp.t.lower, comp.t.upper) == (pytest.approx(low), pytest.approx(high))


def test_sign_flip_exact_matches_brute_force():
    import itertools

    from plybench.analysis.statistics.paired import sign_flip_p

    # all positive: only the identity and the full flip are as extreme, so p = 2 / 2^5
    assert sign_flip_p([0.2, 0.5, 0.1, 0.3, 0.4]) == (pytest.approx(2 / 32), True)
    # ties and zeros: count by brute force over every sign vector
    diffs = [0.5, -0.5, 0.0, 1.0, 0.5, -0.25]
    observed = abs(sum(diffs) / len(diffs))
    extreme = sum(abs(sum(s * d for s, d in zip(signs, diffs)) / len(diffs)) >= observed - 1e-12 for signs in itertools.product((1, -1), repeat=len(diffs)))
    assert sign_flip_p(diffs) == (pytest.approx(extreme / 2 ** len(diffs)), True)
    assert sign_flip_p([0.0, 0.0, 0.0]) == (1.0, True)
    assert sign_flip_p([]) == (None, True)


def test_sign_flip_monte_carlo_is_close_to_exact_and_seeded():
    from plybench.analysis.statistics.paired import sign_flip_p

    diffs = [0.3, -0.1, 0.2, 0.4, -0.2, 0.1, 0.3, 0.0, 0.2, -0.3, 0.5, 0.1, 0.2, -0.1, 0.4, 0.1, 0.2]
    exact, is_exact = sign_flip_p(diffs, exact_limit=20)
    estimate, is_estimate_exact = sign_flip_p(diffs)
    assert is_exact and not is_estimate_exact
    assert estimate == pytest.approx(exact, abs=0.01)
    assert sign_flip_p(diffs) == (estimate, False)


def test_paired_rates_near_one_leave_the_range_only_with_t():
    from plybench.analysis.statistics.paired import paired_comparison

    # best-arm rates of a learner against a control that never finds the arm: the t-interval passes 1, the bootstraps stay inside [0, 1]
    comp = paired_comparison([1.0, 1.0, 0.9, 1.0, 0.55], [0.0, 0.0, 0.0, 0.0, 0.0])
    assert comp.t.upper > 1.0
    assert 0.0 <= comp.bootstrap.lower <= comp.bootstrap.upper <= 1.0
    assert 0.0 <= comp.percentile.lower <= comp.percentile.upper <= 1.0
    # five positive differences: the smallest sign-flip p there is
    assert comp.permutation_p == pytest.approx(2 / 32) and comp.exact


def test_paired_comparison_degenerate_and_mismatched():
    from plybench.analysis.statistics.paired import METHODS, paired_comparison

    same = paired_comparison([0.5, 0.7, 0.2], [0.5, 0.7, 0.2])
    assert same.difference == 0.0 and same.t_p is None and same.permutation_p == 1.0
    assert same.t.unwrap() == same.bootstrap.unwrap() == same.percentile.unwrap() == (0.0, 0.0, 0.0)
    assert set(same.to_dict()) == {"difference", "n", "t", "bootstrap", "percentile", "permutation"}
    assert set(METHODS) == {"t", "bootstrap", "percentile", "permutation"}
    with pytest.raises(ValueError):
        paired_comparison([1.0, 0.0], [1.0])
    with pytest.raises(ValueError):
        paired_comparison([], [])
