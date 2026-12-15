"""The fast solver (core.minimax.solve_position) against the full one, the mirror symmetry and the position sampler (analysis.position_sampler)."""

from __future__ import annotations

import pyspiel as sp
import pytest
from plyllm import LLMConfig

from plybench.analysis.position_sampler import SEPARATOR, sample_positions
from plybench.analysis.positions import engine_at, mirror_symmetry, state_census
from plybench.app import PlyBench
from plybench.core.minimax import SearchTimeout, load_or_solve, solve_from, solve_game, solve_position

registry = PlyBench(LLMConfig()).registry

# 20 positions each of two MCTS players (50 against 400 simulations) at 8 and at 12 moves left of Connect Four, as the actions played, one column digit each
PATHS_8 = (
    "2143133341443151135544502660656606",
    "3133311534544651354644625502006661",
    "3252233620220656600335535500161164",
    "3222366333226344442116446161110000",
    "3042562542245533356004445020303211",
    "2322550313351121455234441000025310",
    "2322533252253346111600511530416566",
    "0334540031244151120033352225205566",
    "3352644343302425220555354204001066",
    "3553016101103350052251332162202566",
    "3345123425440665534235023642250060",
    "3154434344633611556121143000606600",
    "1333230612033121552522155000665044",
    "3412233523425553626662060365500004",
    "3354020242233300454434212100666655",
    "3302236403340036460226622416111011",
    "1532161131230051625335252356620044",
    "3342425644366322132462300640600011",
    "3302232332644425462606643164101011",
    "3031543351446655664110652222344000",
)
PATHS_12 = (
    "130543441104004105311366334222",
    "214313334144315113554450266065",
    "362135211652023326613636524455",
    "036300551235155133602212263624",
    "435334351335110454454050010011",
    "313331153454465135464462550200",
    "212422553353364631551520310244",
    "034311146443316356003660004552",
    "325223362022065660033553550016",
    "322236633322634444211644616111",
    "304256254224553335600444502030",
    "232255031335112145523444100002",
    "232253325225334611160051153041",
    "343533554550344166641453160122",
    "033454003124415112003335222520",
    "335264434330242522055535420400",
    "136346343133444114666060011000",
    "355301610110335005225133216220",
    "565135362424224533455236634420",
    "334512342544066553423502364225",
)


def _state(game: str, path: list[int]) -> sp.State:
    return engine_at(registry, game, path).game.state


def _same_values(state: sp.State) -> None:
    player = state.current_player()
    full = solve_from(state)[player, state.observation_string(player)]
    fast = solve_position(state)
    assert full is not None
    assert {action: fast.Q(action) for action in state.legal_actions()} == {action: full.Q(action) for action in state.legal_actions()}
    assert fast.A() == full.A() and fast.V() == full.V()


def test_both_solvers_give_the_same_values_on_every_tic_tac_toe_state():
    cache = load_or_solve(engine_at(registry, "tic_tac_toe:", []).game)
    rows = state_census(registry, "tic_tac_toe:")
    assert len(rows) == 4520
    for row in rows:
        state = _state("tic_tac_toe:", row.path)
        player = state.current_player()
        full = cache[player, str(state)]
        fast = solve_position(state)
        assert full is not None
        assert {a: fast.Q(a) for a in state.legal_actions()} == {a: full.Q(a) for a in state.legal_actions()} and fast.A() == full.A()


@pytest.mark.parametrize("key", ["nim", "inverse_nim", "story_nim", "modified_nim"])
def test_both_solvers_give_the_same_values_on_every_nim_state(key: str):
    # the observation of nim does not tell the player to move, so the table must key by player too
    cache = solve_game(engine_at(registry, f"{key}:", []).game)
    seen: set[tuple[int, str]] = set()

    def walk(state: sp.State) -> None:
        player = state.current_player()
        if state.is_terminal() or (player, str(state)) in seen:
            return
        seen.add((player, str(state)))
        full, fast = cache[player, state.observation_string(player)], solve_position(state)
        assert full is not None
        assert {a: fast.Q(a) for a in state.legal_actions()} == {a: full.Q(a) for a in state.legal_actions()}
        for action in state.legal_actions():
            walk(state.child(action))

    walk(engine_at(registry, f"{key}:", []).game.state.clone())
    assert len(seen) > 500


def test_both_solvers_give_the_same_values_on_connect_four_positions_of_mcts_play():
    assert len(PATHS_8) == len(PATHS_12) == 20
    for digits in PATHS_8 + PATHS_12:
        state = _state("connect_four:", [int(digit) for digit in digits])
        assert not state.is_terminal()
        _same_values(state)


def test_a_search_over_the_time_limit_raises_and_a_state_without_a_move_is_refused():
    with pytest.raises(SearchTimeout):
        solve_position(_state("connect_four:", []), max_seconds=0.0)
    with pytest.raises(ValueError, match="where a player moves"):
        solve_position(_state("tic_tac_toe:", [0, 3, 1, 4, 2]))


def test_mirror_symmetry_is_the_smaller_of_the_board_and_its_mirror():
    board = "...\n.x.\nxo.\n"
    assert mirror_symmetry(board) == mirror_symmetry("...\n.x.\n.ox\n") == min(board, "...\n.x.\n.ox\n")
    assert mirror_symmetry(mirror_symmetry(board)) == mirror_symmetry(board)


def test_the_mirror_of_a_position_has_mirrored_values():
    for digits in PATHS_12 + PATHS_8:
        path = [int(digit) for digit in digits]
        state, mirrored = _state("connect_four:", path), _state("connect_four:", [6 - action for action in path])
        assert mirror_symmetry(str(state)) == mirror_symmetry(str(mirrored))
        values, mirrored_values = solve_position(state), solve_position(mirrored)
        assert {6 - action: values.Q(action) for action in state.legal_actions()} == {action: mirrored_values.Q(action) for action in mirrored.legal_actions()}
        assert sorted(6 - action for action in values.A()) == sorted(mirrored_values.A())


SOURCE = f"random:{SEPARATOR}random:"


def test_the_sampler_is_seeded_keeps_one_non_trivial_position_per_game_and_records_the_source():
    one = sample_positions(registry, "connect_four:", SOURCE, 6, [16, 20], seed=5)
    again = sample_positions(registry, "connect_four:", SOURCE, 6, [16, 20], seed=5)
    assert [p.census.path for p in one.solved] == [p.census.path for p in again.solved] and one.games == 6 and one.timeouts == 0
    assert {p.source for p in one.solved} == {SOURCE} and {p.seed for p in one.solved} <= set(range(5, 11))
    assert all(p.moves_left in (16, 20) and 42 - len(p.census.path) == p.moves_left for p in one.solved)
    assert [p.swapped for p in one.solved if p.seed in (5, 6)] == [p.seed == 6 for p in one.solved if p.seed in (5, 6)]
    # kept: non-trivial (the moves' values differ), at most one per game, and a solved position
    assert all(p.census.decision and len(set(p.values.values())) > 1 for p in one.kept)
    assert len({p.seed for p in one.kept}) == len(one.kept) and all(p in one.solved for p in one.kept)
    assert len(sample_positions(registry, "connect_four:", SOURCE, 6, [16, 20], seed=5, one_per_game=False).kept) == sum(p.census.decision for p in one.solved)


def test_a_source_needs_two_players():
    with pytest.raises(ValueError, match="two player configs"):
        sample_positions(registry, "connect_four:", "random:", 1, [20])


def test_a_sampled_position_is_a_state_bandit_that_pays_its_values():
    sample = sample_positions(registry, "connect_four:", SOURCE, 10, [16, 18], seed=0)
    assert sample.kept
    position = sample.kept[0]
    game = f"state_bandit:game=connect_four,path={';'.join(str(action) for action in position.census.path)}"
    state = engine_at(registry, game, []).game.state
    assert state.history() == position.census.path
    for action, value in position.values.items():
        assert engine_at(registry, game, [action]).game.state.returns()[state.current_player()] == value


def test_progress_is_called_after_each_game_with_the_sample_so_far():
    seen: list[tuple[int, int]] = []
    sample = sample_positions(registry, "connect_four:", SOURCE, 4, [16], seed=2, progress=lambda s: seen.append((s.games, len(s.kept))))
    assert [games for games, _ in seen] == [1, 2, 3, 4] and seen[-1][1] == len(sample.kept)
