"""Positions of a solved turn-based game, for analyses that ask players in chosen states rather than in played games:
the engine at a path of actions, the reachable decision states, the best moves of a state, and whether a move loses at
once."""

from __future__ import annotations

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
    engine = engine_at(registry, game, [])
    cache = load_or_solve(engine.game)
    seen: set[tuple[int, str]] = set()
    states: list[tuple[int, int, list[int]]] = []

    def walk(state: Any, path: list[int]) -> None:
        if state.is_terminal():
            return
        player, key = state.current_player(), str(state)
        if (player, key) not in seen:
            seen.add((player, key))
            avq = cache[player, key]
            if avq is not None and avq.classify_state(state.legal_actions(), -1.0) is StateClass.DECISION:
                states.append((player, len(path), path))
        for action in state.legal_actions():
            walk(state.child(action), path + [action])

    walk(engine.game.state.clone(), [])
    return states, cache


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
