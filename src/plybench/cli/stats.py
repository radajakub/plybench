from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from plybench.analysis.stats.store_stats import STATS_VERSION, list_matchup_folders, update_folders
from plybench.app import PlyBench
from plybench.common.store import stats_store

# CLI for computing and backfilling precomputed matchup, game and step statistics into plystore's stats_* tables.
# Examples:
#   uv run plybench-stats status
#   uv run plybench-stats update --experiment ttt_10
#   uv run plybench-stats backfill --dry-run


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--all-phases", action="store_true", help="include training epoch phase matchups in addition to benchmarks")
    parser.add_argument("--stats-version", type=int, default=STATS_VERSION, help=f"stats schema/math version (default: {STATS_VERSION})")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")


def _add_compute(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--confidence", type=float, default=0.95, help="confidence level for intervals (default: 0.95)")
    parser.add_argument("--include-fails", action="store_true", help="count player move failures inside loss_rate")


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False))
        return
    for key, value in payload.items():
        if key == "folders" and isinstance(value, list):
            print(f"folders: {len(value)}")
            for folder in value:
                print(f"  {folder}")
        elif key == "errors" and isinstance(value, list):
            for err in value:
                print(f"  ERROR {err['folder']}: {err['error']}", file=sys.stderr)
        else:
            print(f"{key}: {value}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compute and backfill precomputed PlyBench statistics into plystore.")
    commands = parser.add_subparsers(dest="command", required=True)

    status = commands.add_parser("status", help="list stale or missing matchup folders")
    status.add_argument("--experiment", help="limit to one experiment")
    _add_common(status)

    update = commands.add_parser("update", help="compute and upsert stats for an experiment or explicit folder(s)")
    scope = update.add_mutually_exclusive_group(required=True)
    scope.add_argument("--experiment", help="experiment name under results/benchmarks/<experiment>")
    scope.add_argument("--folder", action="append", dest="folders", help="explicit matchup folder (repeatable)")
    update.add_argument("--force", action="store_true", help="recompute even when stats are already up to date")
    _add_common(update)
    _add_compute(update)

    backfill = commands.add_parser("backfill", help="compute stats for every missing or stale matchup folder")
    backfill.add_argument("--experiment", help="limit to one experiment")
    backfill.add_argument("--dry-run", action="store_true", help="list folders that would be updated without writing")
    _add_common(backfill)
    _add_compute(backfill)

    args = parser.parse_args(argv)
    target = stats_store()
    benchmarks_only = not args.all_phases

    if args.command == "status":
        stale = target.stale_matchup_folders(experiment=args.experiment, stats_version=args.stats_version, benchmarks_only=benchmarks_only)
        _emit({"stale": len(stale), "stats_version": args.stats_version, "folders": stale}, args.json)
        return

    if args.command == "backfill":
        folders = target.stale_matchup_folders(experiment=args.experiment, stats_version=args.stats_version, benchmarks_only=benchmarks_only)
        if args.dry_run:
            _emit({"dry_run": True, "would_update": len(folders), "folders": folders}, args.json)
            return
        app = PlyBench()
        result = update_folders(folders, app, target, confidence=args.confidence, include_fails=args.include_fails, stats_version=args.stats_version)
        _emit(result, args.json)
        if result["failed"]:
            sys.exit(1)
        return

    if args.folders:
        folders = [folder.rstrip("/") for folder in args.folders]
    elif args.force:
        folders = list_matchup_folders(experiment=args.experiment, benchmarks_only=benchmarks_only)
    else:
        folders = target.stale_matchup_folders(experiment=args.experiment, stats_version=args.stats_version, benchmarks_only=benchmarks_only)
    app = PlyBench()
    result = update_folders(folders, app, target, confidence=args.confidence, include_fails=args.include_fails, stats_version=args.stats_version)
    _emit(result, args.json)
    if result["failed"]:
        sys.exit(1)
