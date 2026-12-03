"""Positions of a solved game (plybench.analysis.positions), on tic-tac-toe."""

from __future__ import annotations

from plybench.analysis.positions import best_moves, decision_states, engine_at, loses_at_once
from plybench.common.enums import StateClass
from plybench.games.builtins import register_builtin_games
from plybench.registry import Registry

registry = Registry()
register_builtin_games(registry)
GAME = "tic_tac_toe:"


def test_engine_at_plays_the_actions_from_the_start():
    engine = engine_at(registry, GAME, [4, 0])
    assert engine.game.state.history() == [4, 0]


def test_decision_states_are_unique_and_each_has_a_worse_move():
    states, cache = decision_states(registry, GAME)
    assert states and len({tuple(path) for _, _, path in states}) == len(states)
    for player, depth, path in states[:50]:
        state = engine_at(registry, GAME, path).game.state
        assert state.current_player() == player and len(path) == depth
        avq = cache[player, str(state)]
        assert avq is not None and avq.classify_state(state.legal_actions(), -1.0) is StateClass.DECISION


def test_best_moves_and_a_move_that_loses_at_once():
    # x on 0 and 1 (top row), o on 3 and 4: x to move, 2 wins at once
    _, cache = decision_states(registry, GAME)
    engine, avq, numbers, best = best_moves(registry, GAME, [0, 3, 1, 4], cache)
    assert numbers[next(iter(best))] in avq.A() and len(numbers) == 5
    state = engine.game.state
    win = next(string for string, number in numbers.items() if number == 2)
    assert win in best
    assert not loses_at_once(state, 2)
    # anything else leaves the win unplayed (and o then wins on 5)
    assert all(loses_at_once(state, number) for number in numbers.values() if number != 2)
