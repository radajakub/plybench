from __future__ import annotations

import asyncio
import json
import math
import sys

import pytest
from test_learnable import _Stub
from test_status import _op

from plybench.analysis.catalog import CATALOG, Curves, Series, catalog, check_spec, compute
from plybench.cli import metrics
from plybench.common.enums import MetricName
from plybench.harness.training.training import TrainingHarness


# Synthetic curves (made-up values, not results): two players on the same three units, five points each (epochs 0..4)
class _Curves(Curves):
    def __init__(self, data: dict[str, Series]) -> None:
        self.data = data

    def series(self, player: str, metric: MetricName) -> Series:
        return self.data.get(player, {})


UNITS = [("bandit:a", "none:", "num_epochs=4", replicate) for replicate in range(3)]
CURVES = _Curves(
    {
        "learner": {UNITS[0]: [0.0, 0.5, 0.9, 1.0, 1.0], UNITS[1]: [0.0, 0.3, 0.6, 0.8, 0.9], UNITS[2]: [0.0, 0.0, 0.2, 0.7, 0.7]},
        "control": {UNITS[0]: [0.0, 0.0, 0.1, 0.0, 0.0], UNITS[1]: [0.0, 0.1, 0.0, 0.0, 0.1], UNITS[2]: [0.0, 0.0, 0.0, 0.1, 0.0]},
        "short": {UNITS[0]: [0.0, 1.0]},
        "undefined": {UNITS[0]: [math.nan, math.nan, math.nan, math.nan, math.nan]},
    }
)


def _one(entry: dict, curves: Curves = CURVES) -> dict:
    return compute({"statistics": {"s": entry}}, curves)["s"]


def test_mean_over_an_epoch_and_a_range_with_negative_epochs():
    last = _one({"name": "mean", "metric": "optimality_rate", "player": "learner", "epochs": -1})
    assert last["value"] == pytest.approx((1.0 + 0.9 + 0.7) / 3) and last["n"] == 3
    assert {"t", "bootstrap", "percentile"} <= set(last) and last["t"]["lower"] < last["value"] < last["t"]["upper"]
    window = _one({"name": "mean", "metric": "optimality_rate", "player": "learner", "epochs": [-2, -1]})
    assert window["value"] == pytest.approx((1.0 + 1.0 + 0.8 + 0.9 + 0.7 + 0.7) / 6)
    assert [run["value"] for run in window["runs"]] == [pytest.approx(1.0), pytest.approx(0.85), pytest.approx(0.7)]


def test_convergence_and_first_epoch():
    converged = _one({"name": "convergence", "metric": "optimality_rate", "player": "learner", "first": -2, "second": -1})
    assert converged["value"] == pytest.approx((0.0 + 0.1 + 0.0) / 3) and converged["max"] == pytest.approx(0.1)
    first = _one({"name": "first_epoch", "metric": "optimality_rate", "player": "learner", "threshold": 0.8, "after": 1})
    assert [run["value"] for run in first["runs"]] == [2, 3, None]
    assert first["reached"] == pytest.approx(2 / 3) and first["mean"] == 2.5 and first["max"] == 3
    # `after` defaults to the baseline: epochs from 1 on
    assert [run["value"] for run in _one({"name": "first_epoch", "metric": "optimality_rate", "player": "learner", "threshold": 0.5})["runs"]] == [1, 2, 3]


def test_paired_matches_units_and_reports_every_method():
    paired = _one({"name": "paired", "metric": "optimality_rate", "player": "learner", "control": "control", "epochs": -1})
    assert paired["difference"] == pytest.approx((1.0 + 0.8 + 0.7) / 3) and paired["n"] == 3
    assert set(paired) == {"difference", "n", "t", "bootstrap", "percentile", "permutation", "runs"}
    # three positive differences: the smallest sign-flip p there is, 2 / 2^3
    assert paired["permutation"] == {"p": pytest.approx(0.25), "exact": True}
    assert paired["runs"][1] == {"run": "bandit:a | none: | num_epochs=4 | replicate 1", "player": pytest.approx(0.9), "control": pytest.approx(0.1)}
    with pytest.raises(ValueError, match="same units"):
        _one({"name": "paired", "metric": "optimality_rate", "player": "learner", "control": "short", "epochs": 1})


def test_undefined_values_and_bad_epochs_and_players():
    undefined = _one({"name": "mean", "metric": "optimality_rate", "player": "undefined", "epochs": -1})
    assert undefined["value"] is None and json.dumps(undefined, allow_nan=False)
    with pytest.raises(ValueError, match="outside"):
        _one({"name": "mean", "metric": "optimality_rate", "player": "short", "epochs": 3})
    with pytest.raises(ValueError, match="no runs"):
        _one({"name": "mean", "metric": "optimality_rate", "player": "nobody", "epochs": 1})
    curve = _one({"name": "curve", "metric": "optimality_rate", "player": "learner"})
    assert [point["value"] for point in curve["epochs"]] == [pytest.approx(v) for v in (0.0, 0.8 / 3, 1.7 / 3, 2.5 / 3, 2.6 / 3)]


def test_check_spec_finds_every_problem_without_results():
    players, epochs = {"learner", "control"}, {4}
    good = {"statistics": {"learns": {"name": "paired", "metric": "optimality_rate", "player": "learner", "control": "control", "epochs": [-2, -1]}}, "confidence": 0.95}
    assert check_spec(good, players, epochs) == []
    bad = {
        "statistics": {
            "a.b": {"name": "mean", "metric": "optimality_rate", "player": "learner", "epochs": 1},
            "unknown": {"name": "median"},
            "extra": {"name": "mean", "metric": "speed", "player": "someone", "epochs": 9, "window": 3},
            "missing": {"name": "first_epoch", "metric": "win_rate", "player": "learner"},
            "order": {"name": "mean", "metric": "win_rate", "player": "learner", "epochs": [3, 1]},
        },
        "seeds": [1],
    }
    problems = "\n".join(check_spec(bad, players, epochs))
    for expected in (
        "'a.b'",
        "unknown: `name`",
        "unknown parameters window",
        "unknown metric speed",
        "someone is not a trainee",
        "epoch 9 is outside",
        "missing parameter threshold",
        "first comes after",
        "unknown spec keys: seeds",
    ):
        assert expected in problems
    assert check_spec({}, players, epochs) == ["the spec needs `statistics`: {label: {name, ...parameters}}"]


def test_the_catalog_describes_every_statistic_and_method():
    listed = catalog()
    assert [statistic["name"] for statistic in listed["statistics"]] == list(CATALOG)
    assert all(statistic["description"] and statistic["output"] and all(param["description"] for param in statistic["params"]) for statistic in listed["statistics"])
    assert set(listed["intervals"]) == {"t", "bootstrap", "percentile"} and set(listed["paired_methods"]) == {"t", "bootstrap", "percentile", "permutation"}


# A real training run on the bandit: the stub presses red, the worst arm before the switch and the best after it
GAME = "bandit:p=0;1,switch=4/5;1/5,switch_epoch=2,rules=hidden"


def _harness() -> TrainingHarness:
    _Stub.proposed, _Stub.fail_at, _Stub.nothing_at = [], None, set()
    return TrainingHarness(
        "metrics", _op(), [GAME], ["stub:"], ["none:"], ["none:"], ["num_epochs=3,num_training_games=2,num_test_games=3"], 2, seed=0, labels={"stub:": "learner"}
    )


def _main(monkeypatch, harness: TrainingHarness, *args: str) -> None:
    monkeypatch.setattr(metrics, "training_from_args", lambda op, parsed: harness)
    monkeypatch.setattr(sys, "argv", ["plybench-metrics", "--experiment", "metrics", *args])
    metrics.main()


def test_the_cli_checks_and_computes_on_a_saved_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    harness = _harness()
    asyncio.run(harness.run(sync=True))
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "statistics": {
                    "before": {"name": "mean", "metric": "optimality_rate", "player": "learner", "epochs": 1},
                    "after": {"name": "mean", "metric": "optimality_rate", "player": "learner", "epochs": [2, -1]},
                    "switched": {"name": "first_epoch", "metric": "optimality_rate", "player": "learner", "threshold": 0.5, "after": 1},
                }
            }
        )
    )
    with pytest.raises(SystemExit) as checked:
        _main(monkeypatch, harness, "--spec", str(spec), "--metrics", "out.json", "--check", "--json")
    assert checked.value.code == 0 and json.loads(capsys.readouterr().out) == {"problems": [], "models": [], "outputs": ["out.json"]}

    _main(monkeypatch, harness, "--spec", str(spec), "--metrics", str(tmp_path / "out.json"))
    result = json.loads((tmp_path / "out.json").read_text())
    # the optimality rate scores red against the epoch's arms: never best before the switch, always after it
    assert (result["before"]["value"], result["after"]["value"], result["before"]["n"]) == (0.0, 1.0, 2)
    assert [run["value"] for run in result["switched"]["runs"]] == [2, 2]
    assert result["_meta"]["tester"] == "none:" and result["_meta"]["spec"]["statistics"]["before"]["epochs"] == 1


def test_the_cli_check_reports_problems_as_json(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"statistics": {"s": {"name": "paired", "metric": "optimality_rate", "player": "learner", "control": "control", "epochs": 1}}}))
    with pytest.raises(SystemExit) as checked:
        _main(monkeypatch, _harness(), "--spec", str(spec), "--check", "--json")
    assert checked.value.code == 1 and "control is not a trainee" in json.loads(capsys.readouterr().out)["problems"][0]
