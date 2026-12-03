from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from plyllm import LLMConfig

from plybench.analysis.stats.compute import compute_matchup_stats
from plybench.analysis.stats.store_stats import STATS_VERSION, build_matchup_stats_rows, load_matchup_folder, parent_game_type, update_folders
from plybench.app import PlyBench
from plybench.cli import stats as stats_cli
from plybench.common.enums import MetricName, StateClass
from plybench.common.store import FileStore, RecordExists, stats_store, use_store
from plybench.harness.benchmark.benchmark import Benchmark

# End-to-end tests for plybench-stats (store_stats + CLI) using an in-memory StatsStore over real seeded Tic-Tac-Toe and Magic Square games.


class _MemoryStatsStore:
    def __init__(self) -> None:
        self.records: dict[str, Any] = {}
        self.stats_matchups: dict[str, dict[str, Any]] = {}
        self.stats_games: dict[str, list[dict[str, Any]]] = {}
        self.stats_steps: dict[str, list[dict[str, Any]]] = {}
        self.stats_training_runs: dict[str, dict[str, Any]] = {}

    def put(self, key: str, value: Any, *, replace: bool = False) -> None:
        if key in self.records and not replace:
            raise RecordExists(key)
        self.records[key] = json.loads(json.dumps(value, allow_nan=False)) if key.endswith(".json") else value

    def put_many(self, values: Mapping[str, Any]) -> None:
        if there := [key for key in values if key in self.records]:
            raise RecordExists(", ".join(there))
        for key, value in values.items():
            self.put(key, value)

    def get(self, key: str) -> Any | None:
        return self.records.get(key)

    def get_many(self, keys: Sequence[str]) -> dict[str, Any]:
        return {key: self.records[key] for key in keys if key in self.records}

    def exists(self, key: str) -> bool:
        return key in self.records

    def keys(self, prefix: str = "") -> list[str]:
        if not prefix:
            return sorted(self.records)
        return sorted(key for key in self.records if key == prefix or key.startswith(f"{prefix}/"))

    def append(self, key: str, record: Any) -> None:
        self.records.setdefault(key, []).append(record)

    def read_log(self, key: str) -> list[Any]:
        return list(self.records.get(key, []))

    def upsert_matchup_stats(
        self,
        matchup: Mapping[str, Any],
        games: Sequence[Mapping[str, Any]] = (),
        steps: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        folder = matchup["folder"]
        self.stats_matchups[folder] = dict(matchup)
        self.stats_games[folder] = [dict(row) for row in games]
        self.stats_steps[folder] = [dict(row) for row in steps]

    def upsert_training_run_stats(self, run: Mapping[str, Any]) -> None:
        self.stats_training_runs[run["folder"]] = dict(run)

    def delete_matchup_stats(self, folder: str) -> int:
        existed = folder in self.stats_matchups
        self.stats_matchups.pop(folder, None)
        self.stats_games.pop(folder, None)
        self.stats_steps.pop(folder, None)
        return int(existed)

    def stale_matchup_folders(self, *, experiment: str | None = None, stats_version: int = 1, benchmarks_only: bool = True) -> list[str]:
        stale: list[str] = []
        for key in sorted(self.records):
            if not key.endswith("/metadata.json") or not key.startswith("results/"):
                continue
            meta = self.records[key]
            if benchmarks_only and meta.get("place") is not None:
                continue
            if experiment is not None and meta.get("experiment") != experiment:
                continue
            folder = key.rsplit("/", 1)[0]
            game_count = sum(1 for doc in self.records if doc.startswith(f"{folder}/game_") and doc.endswith(".json"))
            current = self.stats_matchups.get(folder)
            if current is None or current.get("source_n_games") != game_count or current.get("stats_version") != stats_version:
                stale.append(folder)
        return stale


def _run_small_benchmark(app: PlyBench, experiment: str, game: str, num_games: int = 4) -> str:
    benchmark = Benchmark(experiment, app, [game], ["optimal:"], ["random:"], num_games, seed=42)
    asyncio.run(benchmark.run(sync=True))
    folders = stats_store().stale_matchup_folders(experiment=experiment)
    assert len(folders) == 1
    return folders[0]


def test_parent_game_type_identifies_obfuscations() -> None:
    assert parent_game_type("tic_tac_toe") is None
    assert parent_game_type("nim") is None
    assert parent_game_type("magic_square") == "tic_tac_toe"
    assert parent_game_type("story_magic_square") == "tic_tac_toe"
    assert parent_game_type("story_nim") == "nim"
    assert parent_game_type("bandit") is None


def test_file_store_is_refused_by_stats_store(tmp_path) -> None:
    use_store(FileStore(tmp_path))
    try:
        with pytest.raises(RuntimeError, match="does not support stats tables"):
            stats_store()
    finally:
        use_store(None)


def test_build_and_upsert_matchup_stats_matches_compute_matchup_stats() -> None:
    mem = _MemoryStatsStore()
    use_store(mem)
    try:
        app = PlyBench(llm_config=LLMConfig())
        ttt_folder = _run_small_benchmark(app, "stats_ttt", "tic_tac_toe:", num_games=4)
        ms_folder = _run_small_benchmark(app, "stats_ms", "magic_square:", num_games=2)

        tracker = load_matchup_folder(ttt_folder, app.registry)
        expected = compute_matchup_stats(tracker, app.registry)
        matchup_row, game_rows, step_rows = build_matchup_stats_rows(ttt_folder, tracker, app.registry, app.llm)

        assert matchup_row["folder"] == ttt_folder
        assert matchup_row["experiment"] == "stats_ttt"
        assert matchup_row["game_type"] == "tic_tac_toe"
        assert matchup_row["parent_game_type"] is None
        assert matchup_row["is_obfuscation"] is False
        assert matchup_row["is_solvable"] is True
        assert matchup_row["i_player_hash"] == tracker.i.hash
        assert matchup_row["o_player_hash"] == tracker.o.hash
        assert matchup_row["n_games"] == 4
        assert matchup_row["source_n_games"] == 4
        assert matchup_row["win_rate"] == expected.metrics.combined.metrics[MetricName.WIN_RATE].value
        assert matchup_row["draw_rate"] == expected.metrics.combined.metrics[MetricName.DRAW_RATE].value
        assert matchup_row["loss_rate"] == expected.metrics.combined.metrics[MetricName.LOSS_RATE].value
        assert matchup_row["score"] == expected.metrics.combined.metrics[MetricName.SCORE].value
        assert matchup_row["optimality_rate"] == pytest.approx(1.0)
        assert matchup_row["regret"] == pytest.approx(0.0)
        assert set(matchup_row["metrics"]) == {"combined", "i_first", "i_second"}
        assert len(game_rows) == 4
        assert len(step_rows) > 0
        assert all(row["is_optimal"] is True and row["state_class"] in {sc.value for sc in StateClass} for row in step_rows)

        # Backfill computes both stale folders, then reports 0 stale.
        result = update_folders(mem.stale_matchup_folders(), app, mem)
        assert result == {"updated": 2, "skipped": 0, "failed": 0, "errors": []}
        assert mem.stale_matchup_folders() == []
        assert mem.stats_matchups[ms_folder]["is_obfuscation"] is True
        assert mem.stats_matchups[ms_folder]["parent_game_type"] == "tic_tac_toe"

        # Version bump marks both folders stale again.
        assert mem.stale_matchup_folders(stats_version=STATS_VERSION + 1) == sorted([ttt_folder, ms_folder])
    finally:
        use_store(None)


def test_stats_cli_status_backfill_and_update(capsys: pytest.CaptureFixture[str]) -> None:
    mem = _MemoryStatsStore()
    use_store(mem)
    try:
        app = PlyBench(llm_config=LLMConfig())
        folder = _run_small_benchmark(app, "cli_ttt", "tic_tac_toe:", num_games=2)

        stats_cli.main(["status", "--json"])
        status_out = json.loads(capsys.readouterr().out)
        assert status_out["stale"] == 1
        assert status_out["folders"] == [folder]

        stats_cli.main(["backfill", "--dry-run", "--json"])
        dry_out = json.loads(capsys.readouterr().out)
        assert dry_out == {"dry_run": True, "would_update": 1, "folders": [folder]}
        assert mem.stats_matchups == {}

        stats_cli.main(["backfill", "--json"])
        fill_out = json.loads(capsys.readouterr().out)
        assert fill_out == {"updated": 1, "skipped": 0, "failed": 0, "errors": []}
        assert mem.stale_matchup_folders() == []

        # Second backfill does nothing; update --force recomputes.
        stats_cli.main(["backfill", "--json"])
        assert json.loads(capsys.readouterr().out)["updated"] == 0

        stats_cli.main(["update", "--experiment", "cli_ttt", "--force", "--json"])
        assert json.loads(capsys.readouterr().out)["updated"] == 1
    finally:
        use_store(None)
