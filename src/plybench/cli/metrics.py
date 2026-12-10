"""Compute named statistics over a training experiment's learning curves (the catalog in plybench.analysis.catalog) and write them as a metrics JSON.

Examples:
    uv run plybench-metrics --catalog
    uv run plybench-metrics --experiment bandit-8 --spec spec.json --check --json
    uv run plybench-metrics --experiment bandit-8 --spec spec.json --metrics metrics.json

A spec names the statistics by a label of yours, e.g.
    {"statistics": {"learns": {"name": "paired", "metric": "optimality_rate", "player": "learner", "control": "control", "epochs": 5}},
     "tester": "none:", "confidence": 0.95}
and the metrics JSON holds each result under its label (learns.difference, learns.bootstrap.lower, learns.permutation.p, ...), so a criterion can
name it. Nothing is played and no model is called.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from plybench.analysis.catalog import Curves, Series, Unit, catalog, check_spec, compute
from plybench.analysis.training import LearningCurve, TrainingAnalysis
from plybench.cli.shared import add_training_source_args, build_op, training_from_args
from plybench.common.enums import MetricName
from plybench.common.provenance import provenance
from plybench.configs.player_config import PlayerConfig
from plybench.configs.training_config import TrainingConfig
from plybench.configs.training_run import TrainingRun, TrainingRunKey
from plybench.harness.training.training import TrainingHarness


class TrainingCurves(Curves):
    # the curves of a saved training experiment against one tester, each run's computed once (its games loaded one phase at a time)
    def __init__(self, harness: TrainingHarness, tester: PlayerConfig, include_fails: bool = False) -> None:
        self.harness = harness
        self.tester = tester
        self.results = harness.get_results(progress=False, games=False)
        self.analysis = TrainingAnalysis(self.results, harness.op.registry, include_fails=include_fails)
        self.curves: dict[TrainingRunKey, LearningCurve] = {}

    def _is(self, run: TrainingRun, player: str) -> bool:
        config = run.trainee.to_string()
        return player in (config, self.harness.labels.get(config))

    def series(self, player: str, metric: MetricName) -> Series:
        series: Series = {}
        for run in self.results.runs:
            if not self._is(run, player):
                continue
            if run.key not in self.curves:
                self.curves[run.key] = self.analysis.curve(run, self.tester, load_games=True)
            try:
                values = self.curves[run.key].values(metric)
            except KeyError:
                raise ValueError(f"{metric.value} is not computed for {run.game.to_string()} (optimality_rate and regret need a solvable game)") from None
            unit: Unit = (run.game.to_string(), run.trainer.to_string(), run.training_config.to_string(), run.replicate)
            series[unit] = values
        return series


def _players(harness: TrainingHarness) -> set[str]:
    configs = {harness.op.registry.player_config(value).to_string() for value in harness.player_configs}
    return configs | set(harness.player_configs) | {label for config, label in harness.labels.items() if config in configs}


def _tester(harness: TrainingHarness, spec: dict[str, Any]) -> tuple[PlayerConfig | None, list[str]]:
    # the spec's tester, or the experiment's only one
    testers = [harness.op.registry.player_config(value) for value in harness.tester_configs]
    if "tester" in spec:
        wanted = harness.op.registry.player_config(spec["tester"])
        found = [tester for tester in testers if tester.hash == wanted.hash]
        return (found[0], []) if found else (None, [f"tester {spec['tester']} is not a tester of the experiment ({', '.join(harness.tester_configs)})"])
    if len(testers) == 1:
        return testers[0], []
    return None, [f"the experiment has {len(testers)} testers; name one in the spec (`tester`)"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_training_source_args(parser)
    parser.add_argument("--catalog", action="store_true", help="print the catalog (statistics, parameters, outputs, interval methods) as JSON, then exit")
    parser.add_argument("--spec", type=Path, help="the JSON file naming the statistics to compute")
    parser.add_argument("--metrics", type=Path, help="where to write the metrics JSON (default: print it)")
    parser.add_argument("--include-fails", action="store_true", help="count invalid-move failures as losses (as plybench-plot-training)")
    parser.add_argument("--check", action="store_true", help="check the spec against the experiment without reading any result, then exit (exit 1 on a problem)")
    parser.add_argument("--json", action="store_true", help="with --check: print {problems, models, outputs} as JSON")
    args = parser.parse_args()

    if args.catalog:
        print(json.dumps(catalog(), indent=2))
        return
    if args.spec is None:
        parser.error("--spec is required (or --catalog)")

    op = build_op()
    harness = training_from_args(op, args)
    try:
        spec = json.loads(args.spec.read_text())
    except (OSError, json.JSONDecodeError) as error:
        spec, problems = {}, [f"cannot read the spec {args.spec}: {error}"]
    else:
        epochs = {TrainingConfig.from_string(value).num_epochs for value in harness.training_configs}
        problems = check_spec(spec, _players(harness), epochs) if isinstance(spec, dict) else ["the spec must be a JSON object"]
        problems += _tester(harness, spec)[1] if isinstance(spec, dict) else []

    if args.check:
        outputs = [str(args.metrics)] if args.metrics is not None else []
        print(json.dumps({"problems": problems, "models": [], "outputs": outputs}) if args.json else ("\n".join(problems) or "the spec is fine"))
        raise SystemExit(1 if problems else 0)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        raise SystemExit(1)

    tester, _ = _tester(harness, spec)
    assert tester is not None  # checked above
    statistics = compute(spec, TrainingCurves(harness, tester, include_fails=args.include_fails))
    metrics = statistics | {
        "_meta": {"experiment": harness.experiment, "tester": tester.to_string(), "confidence": spec.get("confidence", 0.95), "spec": spec, "provenance": provenance()}
    }
    text = json.dumps(metrics, indent=2, allow_nan=False)
    if args.metrics is None:
        print(text)
    else:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(text + "\n")
        print(f"wrote {len(statistics)} statistics to {args.metrics}")


if __name__ == "__main__":
    main()
