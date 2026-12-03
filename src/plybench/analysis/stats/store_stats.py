from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import is_dataclass
from pathlib import Path
from typing import Any

from plyllm import LLM, ModelConfig

from plybench.analysis.recognition import original_game_name, recognizable
from plybench.analysis.replay import TurnBasedReplayer, build_replayer
from plybench.analysis.statistics.bundle import CIBundle, mean_bundle, ratio_bundle
from plybench.analysis.statistics.distribution import Distribution
from plybench.analysis.stats.compute import compute_matchup_stats
from plybench.analysis.stats.matchup_stats import MatchupMetrics
from plybench.analysis.usage import TokenUsage, game_usage, player_model
from plybench.app import PlyBench
from plybench.common.enums import MetricName, StateClass
from plybench.common.paths import BenchmarkPathBuilder
from plybench.common.serializable import record_of
from plybench.common.store import StatsStore, store
from plybench.configs.game_config import GameConfig
from plybench.configs.player_config import PlayerConfig
from plybench.registry import Registry
from plybench.trackers.game_tracker import GameTracker
from plybench.trackers.result_tracker import ResultTracker

# Computes derived matchup, game and step statistics (including confidence intervals, solver optimality/regret, recognition and per-seat token/cost
# totals) from raw records in the configured store and writes them into the store's stats_* tables (plystore). Reuses compute_matchup_stats,
# TurnBasedReplayer and usage accounting so the precomputed numbers match plybench's analysis modules exactly.

STATS_VERSION = 1
_GAME_FILE = re.compile(r"^game_(\d+)\.json$")


def _finite(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _bundle_value(metrics: dict[MetricName, CIBundle], name: MetricName) -> float | None:
    bundle = metrics.get(name)
    return _finite(bundle.value) if bundle is not None else None


def _bundle_n(metrics: dict[MetricName, CIBundle], name: MetricName) -> int | None:
    bundle = metrics.get(name)
    return int(bundle.n) if bundle is not None and bundle.n is not None else None


def _split_json(metrics: MatchupMetrics) -> dict[str, Any]:
    by_name = metrics.metrics
    out: dict[str, Any] = {"n_games": metrics.n_games}
    for name, bundle in by_name.items():
        out[name.value] = bundle.to_dict()
    in_bundle = by_name.get(MetricName.INPUT_TOKENS_PER_GAME)
    out_bundle = by_name.get(MetricName.OUTPUT_TOKENS_PER_GAME)
    out["total_input_tokens"] = round(in_bundle.value * in_bundle.n) if in_bundle is not None and in_bundle.value is not None and in_bundle.n else 0
    out["total_output_tokens"] = round(out_bundle.value * out_bundle.n) if out_bundle is not None and out_bundle.value is not None and out_bundle.n else 0
    return out


def parent_game_type(game_key: str) -> str | None:
    # Base game key for obfuscated variants (e.g. magic_square -> tic_tac_toe, story_nim -> nim); None for base games or unmapped games.
    if not recognizable(game_key):
        return None
    base = original_game_name(game_key).replace(" ", "_")
    return None if base == game_key else base


def _game_params_dict(game: GameConfig) -> dict[str, Any]:
    return record_of(game.params) if is_dataclass(game.params) else {}


def _model_fields(prefix: str, model: ModelConfig | None) -> dict[str, Any]:
    if model is None:
        return {
            f"{prefix}_provider": None,
            f"{prefix}_model": None,
            f"{prefix}_model_key": None,
            f"{prefix}_thinking_enabled": False,
            f"{prefix}_reasoning_effort": None,
        }
    return {
        f"{prefix}_provider": model.provider.value,
        f"{prefix}_model": model.model_name,
        f"{prefix}_model_key": f"{model.provider.value}:{model.model_name}",
        f"{prefix}_thinking_enabled": bool(model.options.thinking_enabled),
        f"{prefix}_reasoning_effort": model.options.reasoning_effort,
    }


def _seat_cost(llm: LLM | None, model: ModelConfig | None, usage: TokenUsage) -> float | None:
    if llm is None or model is None or not usage.calls:
        return None
    if model.provider not in llm.available_providers:
        return None
    try:
        return _finite(llm.calculate_cost(model, usage.tokens))
    except ValueError:
        return None


def _game_and_step_rows(
    folder: str,
    game: GameTracker,
    player: PlayerConfig,
    replayer: TurnBasedReplayer | None,
    confidence: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    player_steps = [step for step in game.steps if step.player_hash == player.hash]
    input_dist = Distribution([step.input_tokens for step in player_steps if step.input_tokens is not None])
    output_dist = Distribution([step.output_tokens for step in player_steps if step.output_tokens is not None])
    game_row: dict[str, Any] = {
        "folder": folder,
        "game_round": game.game_round,
        "total_moves": len(player_steps),
        "total_input_tokens": int(input_dist.total),
        "total_output_tokens": int(output_dist.total),
        "input_tokens_per_move": mean_bundle(input_dist, confidence).to_dict() if input_dist.n else None,
        "output_tokens_per_move": mean_bundle(output_dist, confidence).to_dict() if output_dist.n else None,
        "optimality_rate": None,
        "optimality_rate_non_trivial": None,
        "regret": None,
    }
    if replayer is None:
        return game_row, []

    step_stats = replayer.replay_stats(game, player)
    optimality = Distribution([1.0 if s.is_optimal else 0.0 for s in step_stats])
    non_trivial = Distribution([1.0 if s.is_optimal else 0.0 for s in step_stats if s.state_class == StateClass.DECISION])
    regret = Distribution([s.regret for s in step_stats])
    game_row["optimality_rate"] = ratio_bundle(optimality, confidence).to_dict() if optimality.n else None
    game_row["optimality_rate_non_trivial"] = ratio_bundle(non_trivial, confidence).to_dict() if non_trivial.n else None
    game_row["regret"] = mean_bundle(regret, confidence).to_dict() if regret.n else None
    step_rows = [
        {
            "folder": folder,
            "game_round": game.game_round,
            "seq": s.seq,
            "state_class": s.state_class.value,
            "is_trivial": s.is_trivial,
            "is_optimal": s.is_optimal,
            "regret": _finite(s.regret),
        }
        for s in step_stats
    ]
    return game_row, step_rows


def build_matchup_stats_rows(
    folder: str,
    tracker: ResultTracker,
    registry: Registry,
    llm: LLM | None = None,
    *,
    confidence: float = 0.95,
    include_fails: bool = False,
    stats_version: int = STATS_VERSION,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    games = [game for game in tracker.games if game is not None]
    stats = compute_matchup_stats(tracker, registry, confidence=confidence, include_fails=include_fails)
    combined = stats.metrics.combined.metrics

    solvable = registry.solvable(tracker.game.key)
    replayer = build_replayer(registry, tracker.game) if solvable else None

    i_usage = sum((game_usage(game, tracker.i) for game in games), TokenUsage())
    o_usage = TokenUsage() if tracker.i.hash == tracker.o.hash else sum((game_usage(game, tracker.o) for game in games), TokenUsage())
    i_model = player_model(tracker.i)
    o_model = player_model(tracker.o)
    parent = parent_game_type(tracker.game.key)

    game_rows: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []
    for game in games:
        g_row, s_rows = _game_and_step_rows(folder, game, tracker.i, replayer, confidence)
        game_rows.append(g_row)
        step_rows.extend(s_rows)

    matchup_row: dict[str, Any] = {
        "folder": folder,
        "experiment": tracker.experiment,
        "game_config": tracker.game.to_string(),
        "game_type": tracker.game.key,
        "parent_game_type": parent,
        "is_obfuscation": parent is not None,
        "is_solvable": solvable,
        "game_params": _game_params_dict(tracker.game),
        "i_config": tracker.i.to_string(),
        "o_config": tracker.o.to_string(),
        "i_player_hash": tracker.i.hash,
        "o_player_hash": tracker.o.hash,
        "i_player_type": tracker.i.key.upper(),
        "o_player_type": tracker.o.key.upper(),
        "i_player_params": tracker.i.params.describe(),
        "o_player_params": tracker.o.params.describe(),
        **_model_fields("i", i_model),
        **_model_fields("o", o_model),
        "n_games": len(games),
        "total_moves": sum(len(game.steps) for game in games),
        "i_llm_calls": i_usage.calls,
        "i_input_tokens": i_usage.tokens.input_tokens,
        "i_output_tokens": i_usage.tokens.output_tokens,
        "i_cost_usd": _seat_cost(llm, i_model, i_usage),
        "o_llm_calls": o_usage.calls,
        "o_input_tokens": o_usage.tokens.input_tokens,
        "o_output_tokens": o_usage.tokens.output_tokens,
        "o_cost_usd": _seat_cost(llm, o_model, o_usage),
        "win_rate": _bundle_value(combined, MetricName.WIN_RATE),
        "draw_rate": _bundle_value(combined, MetricName.DRAW_RATE),
        "loss_rate": _bundle_value(combined, MetricName.LOSS_RATE),
        "fail_rate": _bundle_value(combined, MetricName.FAIL_RATE),
        "score": _bundle_value(combined, MetricName.SCORE),
        "optimality_rate": _bundle_value(combined, MetricName.OPTIMALITY_RATE),
        "optimality_rate_non_trivial": _bundle_value(combined, MetricName.OPTIMALITY_RATE_NON_TRIVIAL),
        "regret": _bundle_value(combined, MetricName.REGRET),
        "recognition_rate": _bundle_value(combined, MetricName.RECOGNITION_RATE),
        "input_tokens_per_move": _bundle_value(combined, MetricName.INPUT_TOKENS_PER_MOVE),
        "input_tokens_n": _bundle_n(combined, MetricName.INPUT_TOKENS_PER_MOVE),
        "output_tokens_per_move": _bundle_value(combined, MetricName.OUTPUT_TOKENS_PER_MOVE),
        "output_tokens_n": _bundle_n(combined, MetricName.OUTPUT_TOKENS_PER_MOVE),
        "metrics": {
            "combined": _split_json(stats.metrics.combined),
            "i_first": _split_json(stats.metrics.i_first),
            "i_second": _split_json(stats.metrics.i_second),
        },
        "source_n_games": len(games),
        "stats_version": stats_version,
    }
    return matchup_row, game_rows, step_rows


def load_matchup_folder(folder: str, registry: Registry) -> ResultTracker:
    # Loads metadata.json and every saved game_<round>.json directly from the folder in the configured store, independent of path conventions.
    clean = folder.rstrip("/")
    current = store()
    meta_key = f"{clean}/metadata.json"
    meta = current.get(meta_key)
    if meta is None:
        raise FileNotFoundError(f"no metadata at {meta_key}")
    tracker = ResultTracker.from_dict(meta, registry, BenchmarkPathBuilder())
    game_keys: dict[str, int] = {}
    for key in current.keys(clean):
        if key.rsplit("/", 1)[0] != clean:
            continue
        matched = _GAME_FILE.match(key.rsplit("/", 1)[1])
        if matched is not None:
            game_keys[key] = int(matched.group(1))
    loaded = current.get_many(list(game_keys))
    parsed = {game_keys[key]: GameTracker.from_dict(data, registry) for key, data in loaded.items()}
    max_round = max(parsed, default=0)
    size = max(tracker.n, max_round)
    tracker.games = [parsed.get(r) for r in range(1, size + 1)]
    tracker.completed = set(parsed)
    tracker.base_path = Path(clean)
    tracker.metadata_path = Path(meta_key)
    return tracker


def list_matchup_folders(*, experiment: str | None = None, benchmarks_only: bool = True) -> list[str]:
    current = store()
    prefix = f"results/benchmarks/{experiment}" if (experiment is not None and benchmarks_only) else "results/benchmarks" if benchmarks_only else "results"
    folders: list[str] = []
    for key in current.keys(prefix):
        if not key.endswith("/metadata.json"):
            continue
        folder = key.rsplit("/", 1)[0]
        if experiment is not None and not benchmarks_only:
            meta = current.get(key)
            if not isinstance(meta, dict) or meta.get("experiment") != experiment:
                continue
        folders.append(folder)
    return sorted(folders)


def update_folders(
    folders: Sequence[str],
    app: PlyBench,
    target: StatsStore,
    *,
    confidence: float = 0.95,
    include_fails: bool = False,
    stats_version: int = STATS_VERSION,
) -> dict[str, Any]:
    updated = 0
    skipped = 0
    errors: list[dict[str, str]] = []
    for folder in folders:
        try:
            tracker = load_matchup_folder(folder, app.registry)
            if not any(game is not None for game in tracker.games):
                skipped += 1
                continue
            matchup_row, game_rows, step_rows = build_matchup_stats_rows(
                folder,
                tracker,
                app.registry,
                app.llm,
                confidence=confidence,
                include_fails=include_fails,
                stats_version=stats_version,
            )
            target.upsert_matchup_stats(matchup_row, game_rows, step_rows)
            updated += 1
        except Exception as error:
            errors.append({"folder": folder, "error": str(error)})
    return {"updated": updated, "skipped": skipped, "failed": len(errors), "errors": errors}
