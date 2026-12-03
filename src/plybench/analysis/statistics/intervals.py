from __future__ import annotations

import math
from collections.abc import Sequence
from functools import cache
from typing import Any

import numpy as np
from scipy import stats

from plybench.analysis.statistics.distribution import Distribution
from plybench.common.serializable import Serializable

_BOOTSTRAP_RESAMPLES = 9999
_BOOTSTRAP_SEED = 0


class ConfidenceInterval(Serializable):
    def __init__(self, value: float, lower: float, upper: float) -> None:
        self.value = value
        self.lower = lower
        self.upper = upper

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConfidenceInterval:
        return cls(data["value"], data["lower"], data["upper"])

    def unwrap(self) -> tuple[float, float, float]:
        return (self.value, self.lower, self.upper)

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "lower": self.lower, "upper": self.upper}


# cached: a report computes thousands of intervals at a few confidences and sample sizes, and scipy's ppf was most of its time
@cache
def z_score(confidence: float) -> float:
    return float(stats.norm.ppf(1 - (1 - confidence) / 2))


@cache
def t_score(confidence: float, df: int) -> float:
    return float(stats.t.ppf(1 - (1 - confidence) / 2, df=df))


def wilson_ci(distribution: Distribution, confidence: float = 0.95) -> ConfidenceInterval:
    return _wilson(distribution.ratio, distribution.n, confidence)


def wilson_counts_ci(successes: int, n: int, confidence: float = 0.95) -> ConfidenceInterval:
    return _wilson(successes / n if n else 0.0, n, confidence)


def _wilson(p: float, n: int, confidence: float) -> ConfidenceInterval:
    if n == 0:
        return ConfidenceInterval(0.0, 0.0, 0.0)

    z = z_score(confidence)
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ConfidenceInterval(p, max(0.0, center - half), min(1.0, center + half))


def sem_ci(distribution: Distribution, confidence: float = 0.95) -> ConfidenceInterval:
    n = distribution.n
    mean = distribution.mean
    if n < 2:
        return ConfidenceInterval(mean, mean, mean)

    se = distribution.std(ddof=1) / math.sqrt(n)
    z = z_score(confidence)
    return ConfidenceInterval(mean, mean - z * se, mean + z * se)


def t_ci(distribution: Distribution, confidence: float = 0.95) -> ConfidenceInterval:
    n = distribution.n
    mean = distribution.mean
    if n < 2:
        return ConfidenceInterval(mean, mean, mean)

    se = distribution.std(ddof=1) / math.sqrt(n)
    crit = t_score(confidence, n - 1)
    return ConfidenceInterval(mean, mean - crit * se, mean + crit * se)


def bootstrap_ci(distribution: Distribution, confidence: float = 0.95) -> ConfidenceInterval:
    n = distribution.n
    mean = distribution.mean
    if n < 2 or distribution.std(ddof=1) == 0.0:
        return ConfidenceInterval(mean, mean, mean)

    data = np.asarray(distribution.items, dtype=float)
    try:
        result = stats.bootstrap(
            (data,),
            np.mean,
            confidence_level=confidence,
            n_resamples=_BOOTSTRAP_RESAMPLES,
            method="BCa",
            rng=np.random.default_rng(_BOOTSTRAP_SEED),
        )
    except Exception:
        return ConfidenceInterval(mean, mean, mean)

    return ConfidenceInterval(mean, float(result.confidence_interval.low), float(result.confidence_interval.high))


def percentile_bootstrap_ci(values: Sequence[float], rng: np.random.Generator, resamples: int = 2000, confidence: float = 0.95) -> ConfidenceInterval:
    data = np.array(values, dtype=float)
    means = rng.choice(data, size=(resamples, len(data)), replace=True).mean(axis=1)
    # the tail in percent, rounded so that 0.95 gives exactly 2.5 and 97.5
    tail = round((1 - confidence) * 50, 10)
    return ConfidenceInterval(float(data.mean()), float(np.percentile(means, tail)), float(np.percentile(means, 100 - tail)))
