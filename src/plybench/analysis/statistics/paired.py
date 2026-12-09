from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from plybench.analysis.statistics.distribution import Distribution
from plybench.analysis.statistics.intervals import ConfidenceInterval, bootstrap_ci, percentile_bootstrap_ci, t_ci

# Paired comparisons: two players measured on the same units (e.g. the same game, schedule and replicate), compared by the per-unit differences a - b.
# Every method is computed, so a caller (or an agent) picks one by its description and states why; none is chosen here.

_RESAMPLES = 9999
_SEED = 0
# up to this many pairs the sign-flip test enumerates all 2^n sign vectors (65536 at 16); above it draws _RESAMPLES of them
EXACT_LIMIT = 16

METHODS: dict[str, str] = {
    "t": "paired t-interval and t-test on the differences; assumes roughly normal differences, poor for rates near 0 or 1 at small n (the interval can leave [-1, 1])",
    "bootstrap": "BCa bootstrap interval of the mean difference; no normality assumption, but too narrow below about 10 pairs",
    "percentile": "percentile bootstrap interval of the mean difference; simplest bootstrap, more biased than BCa at small n",
    "permutation": "sign-flip permutation p-value (two-sided) of the mean difference; exact up to 16 pairs, assumes only that the differences are symmetric about 0 under no effect; gives no interval",
}


@dataclass(frozen=True)
class PairedComparison:
    # the mean of a - b over n pairs, with an interval per method and two p-values (t and sign-flip); `exact` says whether the sign-flip p was enumerated
    difference: float
    n: int
    t: ConfidenceInterval
    t_p: float | None
    bootstrap: ConfidenceInterval
    percentile: ConfidenceInterval
    permutation_p: float | None
    exact: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "difference": self.difference,
            "n": self.n,
            "t": self.t.to_dict() | {"p": self.t_p},
            "bootstrap": self.bootstrap.to_dict(),
            "percentile": self.percentile.to_dict(),
            "permutation": {"p": self.permutation_p, "exact": self.exact},
        }


def differences(a: Sequence[float], b: Sequence[float]) -> list[float]:
    if len(a) != len(b):
        raise ValueError(f"paired samples must have the same length ({len(a)} vs {len(b)})")
    return [float(x) - float(y) for x, y in zip(a, b)]


def paired_t_p(diffs: Sequence[float]) -> float | None:
    # two-sided p of the paired t-test; None below two pairs or without variance (the statistic is undefined)
    n = len(diffs)
    if n < 2:
        return None
    sd = float(np.std(diffs, ddof=1))
    if sd == 0.0:
        return None
    t_stat = float(np.mean(diffs)) / (sd / math.sqrt(n))
    return 2.0 * float(stats.t.sf(abs(t_stat), n - 1))


def sign_flip_p(diffs: Sequence[float], exact_limit: int = EXACT_LIMIT, resamples: int = _RESAMPLES, seed: int = _SEED) -> tuple[float | None, bool]:
    # two-sided sign-flip test of the mean difference: the share of sign vectors whose |mean| is at least the observed one; None without pairs
    # exact by enumeration up to exact_limit pairs (the identity is one of them, so p >= 2^-n); above, the Monte Carlo estimate (1 + hits) / (1 + resamples), seeded
    n = len(diffs)
    if n == 0:
        return None, True
    data = np.asarray(diffs, dtype=float)
    observed = abs(float(data.mean()))
    # a small tolerance, so that sign vectors giving the same |mean| up to rounding count as at least as extreme
    tolerance = 1e-12 * max(1.0, observed)
    if n <= exact_limit:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
        means = np.abs(signs @ data) / n
        return float(np.mean(means >= observed - tolerance)), True
    rng = np.random.default_rng(seed)
    signs = rng.choice((1.0, -1.0), size=(resamples, n))
    hits = int(np.sum(np.abs(signs @ data) / n >= observed - tolerance))
    return (1 + hits) / (1 + resamples), False


def paired_comparison(a: Sequence[float], b: Sequence[float], confidence: float = 0.95) -> PairedComparison:
    diffs = differences(a, b)
    if not diffs:
        raise ValueError("no pairs to compare")
    distribution = Distribution(diffs)
    permutation_p, exact = sign_flip_p(diffs)
    if distribution.n < 2 or distribution.std(ddof=1) == 0.0:
        # one pair or identical differences: every interval is the point (as the interval helpers do); the bootstrap would only repeat it
        percentile = ConfidenceInterval(distribution.mean, distribution.mean, distribution.mean)
    else:
        percentile = percentile_bootstrap_ci(diffs, np.random.default_rng(_SEED), resamples=_RESAMPLES, confidence=confidence)
    return PairedComparison(
        difference=distribution.mean,
        n=distribution.n,
        t=t_ci(distribution, confidence),
        t_p=paired_t_p(diffs),
        bootstrap=bootstrap_ci(distribution, confidence),
        percentile=percentile,
        permutation_p=permutation_p,
        exact=exact,
    )
