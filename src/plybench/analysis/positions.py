"""Positions of a solved turn-based game, for analyses that ask players in chosen states rather than in played games:
the engine at a path of actions, the reachable decision states, the best moves of a state, and whether a move loses at
once. A census counts the reachable states of a solved game by the pattern of their moves' values."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from plybench.common.enums import StateClass
from plybench.core.engine import TurnBasedEngine
from plybench.core.minimax import AVQ, AVQCache, load_or_solve
from plybench.registry import Registry


def engine_at(registry: Registry, game: str, actions: list[int]) -> TurnBasedEngine:
    engine = registry.build_engine(registry.game_config(game))
    engine.reset()
    for action in actions:
        engine.game.state.apply_action(action)
    return engine


def decision_states(registry: Registry, game: str) -> tuple[list[tuple[int, int, list[int]]], AVQCache]:
    rows = state_census(registry, game)
    return [(row.player, len(row.path), row.path) for row in rows if row.decision], load_or_solve(engine_at(registry, game, []).game)


def best_moves(registry: Registry, game: str, actions: list[int], cache: AVQCache) -> tuple[TurnBasedEngine, AVQ, dict[str, int], set[str]]:
    engine = engine_at(registry, game, actions)
    state = engine.game.state
    player = state.current_player()
    avq = cache[player, str(state)]
    assert avq is not None, f"no solved value for {actions}"
    moves = engine.game.get_legal_moves(player)
    numbers = {engine.action_class.from_openspiel(move, engine.interface_transformer).to_llm().string: move.number for move in moves}
    return engine, avq, numbers, {string for string, number in numbers.items() if avq.check_optimal(number)}


def loses_at_once(state: Any, number: int) -> bool:
    player = state.current_player()
    after = state.child(number)
    if after.is_terminal():
        return False
    if any(state.child(a).is_terminal() and state.child(a).returns()[player] > 0 for a in state.legal_actions()):
        return True
    opponent = after.current_player()
    return any(after.child(a).is_terminal() and after.child(a).returns()[opponent] > 0 for a in after.legal_actions())


@dataclass(frozen=True)
class CensusState:
    # a reachable non-terminal state (one per player and board), reached by `path`; the moves' values Q come from the mover's side, as counts of wins, draws and losses
    player: int
    path: list[int]
    n_legal: int
    n_win: int
    n_draw: int
    n_loss: int
    n_best: int
    decision: bool  # some legal move is not a best move
    symmetry: str  # the board's canonical form; states with the same player and form are one class

    @property
    def pattern(self) -> str:
        # of a decision state: W1 one winning move (and at most one draw), W1D one winning and several drawing moves, WM several winning moves, D no win and a
        # drawing set with some losing move; other for values that are not win, draw or loss; trivial when every move is best
        if not self.decision:
            return "trivial"
        if self.n_win == 1:
            return "W1D" if self.n_draw >= 2 else "W1"
        if self.n_win >= 2:
            return "WM"
        return "D" if self.n_draw >= 1 and self.n_loss >= 1 else "other"

    @property
    def has_loss(self) -> bool:
        # a move that loses under best play (Q below zero), not one that only misses a win
        return self.n_loss >= 1

    @property
    def single_best(self) -> bool:
        return self.n_best == 1

    @property
    def symmetry_class(self) -> tuple[int, str]:
        return self.player, self.symmetry


def square_symmetry(board: str) -> str:
    # the smallest of the 8 rotations and reflections of a square board written as lines (the observation string of tic-tac-toe)
    grid = [list(row) for row in board.strip().split("\n")]
    forms: list[str] = []
    for _ in range(4):
        grid = [list(row) for row in zip(*grid[::-1])]
        forms.append("\n".join("".join(row) for row in grid))
        forms.append("\n".join("".join(row[::-1]) for row in grid))
    return min(forms)


def mirror_symmetry(board: str) -> str:
    # the smaller of the board and its left-right mirror, for a board written as lines (Connect Four's observation string)
    mirrored = "\n".join(line[::-1] for line in board.split("\n"))
    return min(board, mirrored)


def census_row(state: Any, path: list[int], avq: AVQ, symmetry: Callable[[str], str] | None = None) -> CensusState:
    # the row of a non-terminal state reached by `path`, from its solved values; the board is str(state)
    actions = state.legal_actions()
    values = [avq.Q(action) for action in actions]
    key = str(state)
    return CensusState(
        state.current_player(),
        path,
        len(actions),
        sum(1 for value in values if value > 0),
        sum(1 for value in values if value == 0),
        sum(1 for value in values if value < 0),
        len(avq.A()),
        avq.classify_state(actions, -1.0) is StateClass.DECISION,
        symmetry(key) if symmetry is not None else key,
    )


def state_census(registry: Registry, game: str, symmetry: Callable[[str], str] | None = None) -> list[CensusState]:
    # every reachable non-terminal state of a solved game, once per player and board; `symmetry` maps a board to its canonical form (square_symmetry for a square
    # board; none: every board is its own class). Count the decision states, the patterns or the classes from the rows
    engine = engine_at(registry, game, [])
    cache = load_or_solve(engine.game)
    seen: set[tuple[int, str]] = set()
    rows: list[CensusState] = []

    def walk(state: Any, path: list[int]) -> None:
        if state.is_terminal():
            return
        player, key = state.current_player(), str(state)
        if (player, key) in seen:
            return
        seen.add((player, key))
        avq = cache[player, key]
        assert avq is not None, f"no solved value for {path}"
        rows.append(census_row(state, path, avq, symmetry))
        for action in state.legal_actions():
            walk(state.child(action), path + [action])

    walk(engine.game.state.clone(), [])
    return rows


def symmetry_classes(rows: list[CensusState]) -> list[CensusState]:
    # one state per class (the first found), in the order found
    classes: dict[tuple[int, str], CensusState] = {}
    for row in rows:
        classes.setdefault(row.symmetry_class, row)
    return list(classes.values())
