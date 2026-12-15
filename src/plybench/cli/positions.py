"""Sample exactly solved positions of a game too big to solve from its start (Connect Four), from games of two bots, and report the time of the solves and the yield of
positions where the moves' values differ, per source. No model is called.

Examples:
    uv run plybench-positions --source "mcts:max_simulations=50 vs mcts:max_simulations=50" --games 100
    uv run plybench-positions --source "mcts:max_simulations=50 vs mcts:max_simulations=400" --source "random: vs random:" --games 300 --out positions.jsonl

A position is solved at each of the `--moves-left` counts (for Connect Four the empty cells) that the game reaches; `--out` keeps the non-trivial ones, one per game, with
their source, seed, path of actions and the value of every move. The path is the state of `state_bandit:game=connect_four,path=...`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from plybench.analysis.position_sampler import PositionSample, sample_positions
from plybench.cli.shared import build_op

PATTERNS = ("W1", "W1D", "WM", "D", "other")


def _per_100(count: int, games: int) -> float:
    return 100 * count / games


def report(source: str, sample: PositionSample, moves_left: list[int]) -> None:
    games = sample.games
    print(f"\n{source}: {games} games, {len(sample.solved)} positions solved, {sample.timeouts} over the time limit, {len(sample.kept)} kept (non-trivial, one per game)")
    print("  seconds per solve:")
    for left in moves_left:
        times = sorted(position.seconds for position in sample.solved if position.moves_left == left)
        if times:
            print(f"    {left:2d} moves left: n={len(times):4d} median {statistics.median(times):.2f} p90 {times[int(0.9 * (len(times) - 1))]:.2f} max {times[-1]:.2f}")
    # all solved positions (several per game, so they overlap), per 100 games
    nontrivial = [position for position in sample.solved if position.census.decision]
    by_pattern = Counter(position.census.pattern for position in nontrivial)
    quiet = Counter(position.census.pattern for position in nontrivial if not position.immediate_win)
    print(f"  non-trivial positions per 100 games (all moves left): {_per_100(len(nontrivial), games):.1f}, without an immediate win {_per_100(sum(quiet.values()), games):.1f}")
    print(
        "    by pattern (with / without an immediate win): "
        + ", ".join(f"{p} {_per_100(by_pattern[p], games):.1f} / {_per_100(quiet[p], games):.1f}" for p in PATTERNS if by_pattern[p])
    )
    kept = Counter(position.census.pattern for position in sample.kept)
    print(f"  kept per 100 games: {_per_100(len(sample.kept), games):.1f}; by pattern: " + ", ".join(f"{p} {_per_100(kept[p], games):.1f}" for p in PATTERNS if kept[p]))
    if sample.kept:
        classes = {position.census.symmetry_class for position in sample.kept}
        print(
            f"    legal moves {dict(sorted(Counter(p.census.n_legal for p in sample.kept).items()))}; with a losing move {sum(p.census.has_loss for p in sample.kept)}; "
            f"single best move {sum(p.census.single_best for p in sample.kept)}, several {sum(not p.census.single_best for p in sample.kept)}; "
            f"immediate win {sum(p.immediate_win for p in sample.kept)}; mirror classes {len(classes)}"
        )
        print(f"    by moves left: {dict(sorted(Counter(p.moves_left for p in sample.kept).items()))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", default="connect_four:", help="game config string (default connect_four:)")
    parser.add_argument("--source", action="append", required=True, help='two player configs joined by " vs " (repeat for several sources)')
    parser.add_argument("--games", type=int, default=100, help="games per source (default 100)")
    parser.add_argument("--moves-left", type=int, nargs="+", default=[16, 18, 20, 22, 24], help="positions at these numbers of moves left (default 16 18 20 22 24)")
    parser.add_argument("--seed", type=int, default=0, help="the first game's seed; game i has seed + i (default 0)")
    parser.add_argument("--max-seconds", type=float, help="skip a position whose solve takes longer (counted, not kept)")
    parser.add_argument("--all-per-game", action="store_true", help="keep every non-trivial position of a game, not one")
    parser.add_argument("--out", type=Path, help="write the kept positions as JSON lines")
    parser.add_argument("--progress-every", type=int, default=25, help="print a progress line every this many games (0: none; default 25)")
    args = parser.parse_args()

    registry = build_op().registry
    rows: list[str] = []
    for source in args.source:
        started = time.perf_counter()

        def progress(sample: PositionSample, source: str = source, started: float = started) -> None:
            if args.progress_every > 0 and sample.games % args.progress_every == 0:
                print(
                    f"  game {sample.games}/{args.games}: {len(sample.kept)} kept, {sample.timeouts} over the time limit, {(time.perf_counter() - started) / 60:.1f} min ({source})",
                    flush=True,
                )

        sample = sample_positions(registry, args.game, source, args.games, args.moves_left, args.seed, args.max_seconds, not args.all_per_game, progress=progress)
        report(source, sample, sorted(args.moves_left))
        rows.extend(json.dumps(asdict(position)) for position in sample.kept)
    if args.out is not None:
        args.out.write_text("\n".join(rows) + ("\n" if rows else ""))
        print(f"\nwrote {len(rows)} positions to {args.out}")


if __name__ == "__main__":
    main()
