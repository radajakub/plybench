"""Positions of a solved game (plybench.analysis.positions), on tic-tac-toe."""

from __future__ import annotations

from collections import Counter

from plybench.analysis.positions import best_moves, decision_states, engine_at, loses_at_once, square_symmetry, state_census, symmetry_classes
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


def test_census_counts_the_tic_tac_toe_states():
    rows = state_census(registry, GAME, square_symmetry)
    classes = symmetry_classes(rows)
    assert (len(rows), len(classes)) == (4520, 627)
    assert (sum(row.decision for row in rows), sum(row.decision for row in classes)) == (3191, 431)
    decisions = [row for row in classes if row.decision]
    assert Counter(row.pattern for row in decisions) == {"W1": 173, "W1D": 36, "WM": 111, "D": 111}
    assert (sum(row.single_best for row in decisions), sum(not row.single_best for row in decisions)) == (294, 137)
    assert (sum(row.has_loss for row in rows if row.decision), sum(row.has_loss for row in decisions)) == (2755, 371)
    assert sorted(Counter(row.n_legal for row in decisions).items()) == [(2, 65), (3, 134), (4, 101), (5, 91), (6, 28), (7, 9), (8, 3)]


def test_census_rows_agree_with_the_solver_and_the_decision_states():
    rows = state_census(registry, GAME)
    assert len(symmetry_classes(rows)) == len(rows)  # no symmetry given: every board is a class
    decisions, cache = decision_states(registry, GAME)
    assert {tuple(row.path) for row in rows if row.decision} == {tuple(path) for _, _, path in decisions}
    for row in rows[::200]:
        state = engine_at(registry, GAME, row.path).game.state
        avq = cache[row.player, str(state)]
        assert avq is not None
        values = [avq.Q(action) for action in state.legal_actions()]
        assert (row.n_legal, row.n_win, row.n_draw, row.n_loss, row.n_best) == (len(values), values.count(1), values.count(0), values.count(-1), len(avq.A()))


def test_square_symmetry_is_one_form_for_the_images_of_a_board():
    board = "xo.\n.x.\n..o"
    rotated, mirrored = "..x\n.xo\no..", ".ox\n.x.\no.."
    assert square_symmetry(board) == square_symmetry(rotated) == square_symmetry(mirrored)
    assert square_symmetry(board) != square_symmetry("xo.\n.x.\n.o.")
