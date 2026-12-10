from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from plybench.analysis.statistics.distribution import Distribution
from plybench.analysis.statistics.intervals import ConfidenceInterval, bootstrap_ci, percentile_bootstrap_ci, t_ci
from plybench.analysis.statistics.paired import METHODS as PAIRED_METHODS
from plybench.analysis.statistics.paired import paired_comparison
from plybench.common.enums import MetricName

# The catalog of statistics over a training experiment's learning curves: each has a name, a description and parameters, so an experiment (or an agent)
# names the ones it needs in a spec and plybench computes them after the run. The unit is a run: a trainee's curve on one game, trainer, schedule and
# replicate, against one tester; a statistic summarises the runs of a player, and a paired one matches two players' runs on the same unit.

_RESAMPLES = 9999
_SEED = 0

INTERVALS: dict[str, str] = {
    "t": "t-interval of the mean over runs; assumes roughly normal run values, poor for rates near 0 or 1 at small n (the interval can leave [0, 1])",
    "bootstrap": "BCa bootstrap interval of the mean over runs; no normality assumption, but too narrow below about 10 runs",
    "percentile": "percentile bootstrap interval of the mean over runs; simplest bootstrap, more biased than BCa at small n",
}

# (game, trainer, schedule, replicate): what a run of one player is matched on with a run of another
type Unit = tuple[str, str, str, int]
# per unit, the metric at every epoch of the run (index 0: the untrained baseline)
type Series = dict[Unit, list[float]]


class Curves:
    # the source a statistic reads: per player (its label, or its config string) and metric, the series of its runs
    def series(self, player: str, metric: MetricName) -> Series:
        raise NotImplementedError


@dataclass(frozen=True)
class Param:
    name: str
    kind: str  # metric, player, epoch, epochs, number
    description: str
    required: bool = True
    default: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "description": self.description, "required": self.required} | ({} if self.required else {"default": self.default})


@dataclass(frozen=True)
class Statistic:
    name: str
    description: str
    params: tuple[Param, ...]
    output: str
    compute: Callable[[Curves, dict[str, Any], float], dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "params": [param.to_dict() for param in self.params], "output": self.output}


def unit_name(unit: Unit) -> str:
    game, trainer, schedule, replicate = unit
    return f"{game} | {trainer} | {schedule} | replicate {replicate}"


def resolve_epoch(epoch: int, length: int) -> int:
    # an epoch index into a run of `length` points (epochs 0..length-1); negative counts from the end, as in Python (-1: the last epoch)
    index = epoch + length if epoch < 0 else epoch
    if not 0 <= index < length:
        raise ValueError(f"epoch {epoch} is outside the run's epochs 0..{length - 1}")
    return index


def _window(values: list[float], epochs: int | list[int]) -> float:
    # the mean of one run's values over an epoch or an inclusive range [first, last]
    first, last = (epochs, epochs) if isinstance(epochs, int) else (epochs[0], epochs[1])
    a, b = resolve_epoch(first, len(values)), resolve_epoch(last, len(values))
    if a > b:
        raise ValueError(f"epochs {epochs}: the first comes after the last")
    return float(np.mean(values[a : b + 1]))


def _number(value: float | None) -> float | None:
    # JSON has no NaN: an undefined value (e.g. a rate over no moves) is null, which a criterion reads as missing
    return None if value is None or math.isnan(value) else float(value)


def _interval(interval: ConfidenceInterval) -> dict[str, float | None]:
    return {"lower": _number(interval.lower), "upper": _number(interval.upper)}


def _sample(values: list[float], confidence: float) -> dict[str, Any]:
    # the mean over runs with every interval of INTERVALS
    distribution = Distribution(values)
    if distribution.n < 2 or distribution.std(ddof=1) == 0.0:
        percentile = ConfidenceInterval(distribution.mean, distribution.mean, distribution.mean)
    else:
        percentile = percentile_bootstrap_ci(values, np.random.default_rng(_SEED), resamples=_RESAMPLES, confidence=confidence)
    return {
        "value": _number(distribution.mean),
        "n": distribution.n,
        "t": _interval(t_ci(distribution, confidence)),
        "bootstrap": _interval(bootstrap_ci(distribution, confidence)),
        "percentile": _interval(percentile),
    }


def _runs(series: Series, values: dict[Unit, Any]) -> list[dict[str, Any]]:
    return [{"run": unit_name(unit), "value": values[unit]} for unit in series]


def _metric(params: dict[str, Any]) -> MetricName:
    metric = MetricName.from_value(params["metric"])
    if metric is None:
        raise ValueError(f"unknown metric {params['metric']} (known: {', '.join(MetricName.values())})")
    return metric


def _series(curves: Curves, params: dict[str, Any], player: str = "player") -> Series:
    series = curves.series(params[player], _metric(params))
    if not series:
        raise ValueError(f"no runs of {params[player]}")
    return series


def _curve(curves: Curves, params: dict[str, Any], confidence: float) -> dict[str, Any]:
    series = _series(curves, params)
    lengths = {len(values) for values in series.values()}
    epochs = min(lengths)
    return {
        "epochs": [_sample([values[epoch] for values in series.values()], confidence) for epoch in range(epochs)],
        "runs": _runs(series, {unit: [_number(value) for value in values] for unit, values in series.items()}),
    }


def _mean(curves: Curves, params: dict[str, Any], confidence: float) -> dict[str, Any]:
    series = _series(curves, params)
    per_run = {unit: _window(values, params["epochs"]) for unit, values in series.items()}
    return _sample(list(per_run.values()), confidence) | {"runs": _runs(series, {unit: _number(value) for unit, value in per_run.items()})}


def _convergence(curves: Curves, params: dict[str, Any], confidence: float) -> dict[str, Any]:
    series = _series(curves, params)
    per_run = {unit: abs(values[resolve_epoch(params["first"], len(values))] - values[resolve_epoch(params["second"], len(values))]) for unit, values in series.items()}
    values = list(per_run.values())
    return {
        "value": _number(float(np.mean(values))),
        "max": _number(max(values)),
        "n": len(values),
        "runs": _runs(series, {unit: _number(value) for unit, value in per_run.items()}),
    }


def _first_epoch(curves: Curves, params: dict[str, Any], confidence: float) -> dict[str, Any]:
    series = _series(curves, params)
    after, threshold = params.get("after", 0), float(params["threshold"])
    per_run: dict[Unit, int | None] = {}
    for unit, values in series.items():
        start = resolve_epoch(after, len(values)) + 1
        per_run[unit] = next((epoch for epoch in range(start, len(values)) if values[epoch] >= threshold), None)
    reached = [epoch for epoch in per_run.values() if epoch is not None]
    return {
        "reached": len(reached) / len(per_run),
        "n": len(per_run),
        "mean": float(np.mean(reached)) if reached else None,
        "median": float(np.median(reached)) if reached else None,
        "max": max(reached) if reached else None,
        "runs": _runs(series, per_run),
    }


def _paired(curves: Curves, params: dict[str, Any], confidence: float) -> dict[str, Any]:
    player, control = _series(curves, params), _series(curves, params, "control")
    missing = sorted(unit_name(unit) for unit in set(player) ^ set(control))
    if missing:
        raise ValueError(f"{params['player']} and {params['control']} must have runs on the same units; unmatched: {'; '.join(missing)}")
    units = list(player)
    a = [_window(player[unit], params["epochs"]) for unit in units]
    b = [_window(control[unit], params["epochs"]) for unit in units]
    comparison = paired_comparison(a, b, confidence)
    result = comparison.to_dict()
    for key in ("t", "bootstrap", "percentile"):
        result[key] = {name: _number(value) for name, value in result[key].items()}
    result["difference"] = _number(result["difference"])
    return result | {"runs": [{"run": unit_name(unit), "player": _number(x), "control": _number(y)} for unit, x, y in zip(units, a, b)]}


_METRIC = Param(
    "metric",
    "metric",
    f"the per-epoch metric of a run's tests, one of {', '.join(MetricName.values())}; optimality_rate (the share of optimal moves: for the bandit, of the best arm at that epoch) and regret need a solvable game",
)
_PLAYER = Param("player", "player", "the trainee, by its label in the experiment (or its config string)")
_EPOCHS = Param(
    "epochs",
    "epochs",
    "an epoch, or an inclusive range [first, last]; 0 is the untrained baseline, negative counts from the end (-1: the last epoch); a run's value is the mean over the range",
)

CATALOG: dict[str, Statistic] = {
    statistic.name: statistic
    for statistic in (
        Statistic(
            "curve",
            "the metric at every epoch: the mean over runs with every interval, and each run's values; for reporting, not for a criterion",
            (_METRIC, _PLAYER),
            "epochs[i].value, epochs[i].<interval>.lower|upper, runs",
            _curve,
        ),
        Statistic(
            "mean",
            "the mean over runs of each run's value at an epoch or over a range of epochs, with every interval",
            (_METRIC, _PLAYER, _EPOCHS),
            "value, n, t|bootstrap|percentile.lower|upper, runs",
            _mean,
        ),
        Statistic(
            "convergence",
            "the mean over runs of |value at first - value at second|, and the largest; e.g. how much the last two epochs before a switch differ",
            (_METRIC, _PLAYER, Param("first", "epoch", "the first epoch (negative counts from the end)"), Param("second", "epoch", "the second epoch")),
            "value, max, n, runs",
            _convergence,
        ),
        Statistic(
            "first_epoch",
            "per run, the first epoch after `after` whose value reaches the threshold; the share of runs that reach it, and the mean, median and latest epoch of those that do",
            (
                _METRIC,
                _PLAYER,
                Param("threshold", "number", "the value to reach (>=)"),
                Param("after", "epoch", "count only epochs after this one, e.g. the switch epoch - 1", required=False, default=0),
            ),
            "reached, n, mean, median, max, runs",
            _first_epoch,
        ),
        Statistic(
            "paired",
            "the mean difference player - control of each run's value at an epoch or over a range, the runs matched on game, trainer, schedule and replicate; every paired method",
            (_METRIC, _PLAYER, Param("control", "player", "the trainee compared against, by its label (or its config string)"), _EPOCHS),
            "difference, n, t.lower|upper|p, bootstrap.lower|upper, percentile.lower|upper, permutation.p|exact, runs",
            _paired,
        ),
    )
}


def catalog() -> dict[str, Any]:
    # what an agent reads to choose: every statistic with its parameters and output keys, and what each interval method assumes
    return {"statistics": [statistic.to_dict() for statistic in CATALOG.values()], "intervals": INTERVALS, "paired_methods": PAIRED_METHODS}


def check_spec(spec: dict[str, Any], players: set[str], epochs: set[int]) -> list[str]:
    # the problems of a spec, without reading any result: unknown statistics, parameters, players or metrics, and epochs outside every schedule.
    # `players`: the trainees' labels and config strings; `epochs`: each schedule's num_epochs (a run has num_epochs + 1 points)
    problems: list[str] = []
    entries = spec.get("statistics")
    if not isinstance(entries, dict) or not entries:
        return ["the spec needs `statistics`: {label: {name, ...parameters}}"]
    unknown = sorted(set(spec) - {"statistics", "tester", "confidence"})
    if unknown:
        problems.append(f"unknown spec keys: {', '.join(unknown)} (known: statistics, tester, confidence)")
    for label, entry in entries.items():
        if not label or label.startswith("_") or "." in label:
            problems.append(f"{label!r}: a label is a non-empty name without dots that does not start with _")
        if not isinstance(entry, dict) or entry.get("name") not in CATALOG:
            problems.append(f"{label}: `name` must be one of {', '.join(CATALOG)}")
            continue
        statistic = CATALOG[entry["name"]]
        known = {param.name: param for param in statistic.params}
        extra = sorted(set(entry) - set(known) - {"name"})
        if extra:
            problems.append(f"{label}: unknown parameters {', '.join(extra)} of {statistic.name} (known: {', '.join(known)})")
        for param in statistic.params:
            if param.name not in entry:
                if param.required:
                    problems.append(f"{label}: missing parameter {param.name}")
                continue
            problems += [f"{label}: {problem}" for problem in _check_param(param, entry[param.name], players, epochs)]
    return problems


def _check_param(param: Param, value: Any, players: set[str], epochs: set[int]) -> list[str]:
    match param.kind:
        case "metric":
            return [] if MetricName.from_value(str(value)) is not None else [f"unknown metric {value}"]
        case "player":
            return [] if value in players else [f"{param.name} {value} is not a trainee of the experiment (known: {', '.join(sorted(players))})"]
        case "number":
            return [] if isinstance(value, int | float) and not isinstance(value, bool) else [f"{param.name} must be a number"]
        case "epoch":
            return _check_epochs(param.name, [value], epochs)
        case "epochs":
            if isinstance(value, list) and len(value) == 2:
                return _check_epochs(param.name, value, epochs)
            return _check_epochs(param.name, [value], epochs)
    return []


def _check_epochs(name: str, values: list[Any], epochs: set[int]) -> list[str]:
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in values):
        return [f"{name} must be an epoch (an integer) or [first, last]"]
    problems = []
    for num_epochs in sorted(epochs):
        try:
            indices = [resolve_epoch(value, num_epochs + 1) for value in values]
        except ValueError as error:
            problems.append(f"{name}: {error} (schedule of {num_epochs} epochs)")
            continue
        if len(indices) == 2 and indices[0] > indices[1]:
            problems.append(f"{name} {values}: the first comes after the last")
    return problems


def compute(spec: dict[str, Any], curves: Curves) -> dict[str, Any]:
    # every statistic of a checked spec, by its label; a statistic that cannot be computed (e.g. a metric the game does not produce) raises
    confidence = float(spec.get("confidence", 0.95))
    return {label: CATALOG[entry["name"]].compute(curves, entry, confidence) for label, entry in spec["statistics"].items()}
