"""Statistics of categorical samples, such as the moves chosen in repeated calls: the entropy of a count table and the
total variation distance between two samples, with a bootstrap interval and a permutation test. Nothing here knows
about games or moves."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from plybench.analysis.statistics.intervals import ConfidenceInterval

_RESAMPLES = 2000
_SEED = 0


def entropy_bits(counts: Counter[Hashable]) -> float:
    n = sum(counts.values())
    return -sum(count / n * math.log2(count / n) for count in counts.values() if count) if n else 0.0


def total_variation(a: np.ndarray, b: np.ndarray, labels: int) -> float:
    return 0.5 * float(np.abs(np.bincount(a, minlength=labels) / len(a) - np.bincount(b, minlength=labels) / len(b)).sum())


@dataclass(frozen=True)
class DistanceComparison:
    interval: ConfidenceInterval
    p_value: float

    def to_dict(self) -> dict[str, Any]:
        return {"interval": self.interval.to_dict(), "p_value": self.p_value}


def compare_samples(a: Sequence[str], b: Sequence[str], resamples: int = _RESAMPLES, seed: int = _SEED) -> DistanceComparison:
    labels = sorted(set(a) | set(b))

    x = np.array([labels.index(label) for label in a])
    y = np.array([labels.index(label) for label in b])

    rng = np.random.default_rng(seed)

    observed = total_variation(x, y, len(labels))

    boots = [total_variation(rng.choice(x, len(x)), rng.choice(y, len(y)), len(labels)) for _ in range(resamples)]
    pooled = np.concatenate([x, y])
    shuffled = (rng.permutation(pooled) for _ in range(resamples))

    extreme = sum(total_variation(perm[: len(x)], perm[len(x) :], len(labels)) >= observed - 1e-12 for perm in shuffled)
    low, high = np.percentile(boots, [2.5, 97.5])

    return DistanceComparison(ConfidenceInterval(observed, float(low), float(high)), (extreme + 1) / (resamples + 1))
