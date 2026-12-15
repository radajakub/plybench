"""Positions of a game too big to solve from its start, for analyses that ask players in chosen states (the state bandit of Connect Four): two players play the
game, the play is stopped when a chosen number of moves is left, and the position is solved exactly with `solve_position`. A source is the pair of players, as
configs of the registry (`mcts:max_simulations=50 vs random:`), so any bot of the registry can make positions; the source biases the positions (MCTS play is
tactical, random play leaves immediate wins), so every position keeps it."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from plybench.analysis.positions import CensusState, census_row, mirror_symmetry
from plybench.callbacks.game_callbacks import GameCallbacks
from plybench.core.minimax import SearchTimeout, solve_position
from plybench.registry import Registry
from plybench.utils.seed import derive_seed

SEPARATOR = " vs "


class _StopPlay(Exception):
    pass


@dataclass(frozen=True)
class SampledPosition:
    source: str  # the two player configs, "first vs second"
    seed: int  # the seed of the game that reached the position
    swapped: bool  # the second config sat in the first seat (the seats alternate from game to game)
    moves_left: int  # the longest game minus the moves played; for Connect Four the empty cells
    census: CensusState  # the path of actions from the start, the counts of wins, draws and losses among the moves, the pattern and the mirror class
    values: dict[int, float]  # Q of every legal move, from the mover's side
    immediate_win: bool  # a legal move wins at once
    seconds: float  # the time of the exact solve


@dataclass
class PositionSample:
    games: int = 0
    timeouts: int = 0  # positions whose solve took longer than max_seconds
    solved: list[SampledPosition] = field(default_factory=list)  # every solved position, those where all moves are equal included
    kept: list[SampledPosition] = field(default_factory=list)  # the positions where the moves' values differ, at most one per game


def has_immediate_win(state: Any) -> bool:
    player = state.current_player()
    return any(child.is_terminal() and child.returns()[player] > 0 for child in (state.child(action) for action in state.legal_actions()))


def sample_positions(
    registry: Registry,
    game: str,
    source: str,
    games: int,
    moves_left: Sequence[int],
    seed: int = 0,
    max_seconds: float | None = None,
    one_per_game: bool = True,
    symmetry: Callable[[str], str] | None = mirror_symmetry,
    progress: Callable[[PositionSample], None] | None = None,
) -> PositionSample:
    # `games` games of the source, game i seeded `seed + i`; the positions at each number of `moves_left` that the game reaches are solved. A game that ends before
    # reaching one gives no position for it. With `one_per_game`, `kept` has one of the game's non-trivial positions (chosen by the game's seed), as positions of
    # one game are prefixes of one another. `progress` is called with the sample so far after each game
    first, separator, second = source.partition(SEPARATOR)
    if not separator:
        raise ValueError(f"A source is two player configs joined by {SEPARATOR.strip()!r}, not {source!r}")
    wanted = set(moves_left)
    engine = registry.build_engine(registry.game_config(game))
    longest = engine.game.game.max_game_length()
    configs = [registry.player_config(first), registry.player_config(second)]
    sample = PositionSample()

    for index in range(games):
        game_seed = seed + index
        swapped = index % 2 == 1
        order = configs[::-1] if swapped else configs
        players = (registry.build_player(engine.game, order[0], "i"), registry.build_player(engine.game, order[1], "o"))
        found: dict[int, list[int]] = {}

        def before_move(*_: object) -> None:
            history = engine.game.state.history()
            left = longest - len(history)
            if left in wanted:
                found[left] = list(history)
            if left <= min(wanted):
                raise _StopPlay

        try:
            asyncio.run(engine.play(players, GameCallbacks(before_move_callback=before_move), seed=game_seed))
        except _StopPlay:
            pass
        sample.games += 1

        positions: list[SampledPosition] = []
        for left, path in sorted(found.items(), reverse=True):
            state = engine.game.game.new_initial_state()
            for action in path:
                state.apply_action(action)
            started = time.perf_counter()
            try:
                avq = solve_position(state, max_seconds)
            except SearchTimeout:
                sample.timeouts += 1
                continue
            seconds = time.perf_counter() - started
            values = {action: avq.Q(action) for action in state.legal_actions()}
            positions.append(SampledPosition(source, game_seed, swapped, left, census_row(state, path, avq, symmetry), values, has_immediate_win(state), seconds))
        sample.solved.extend(positions)

        decisions = [position for position in positions if position.census.decision]
        if decisions:
            chosen = [decisions[int(np.random.default_rng(derive_seed(game_seed, "keep")).integers(len(decisions)))]] if one_per_game else decisions
            sample.kept.extend(chosen)
        if progress is not None:
            progress(sample)

    return sample
