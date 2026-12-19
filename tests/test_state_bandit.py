"""The state bandit (plybench.games.state_bandit): a state of tic-tac-toe as a game of one move that pays the move's value under best play."""

from __future__ import annotations

import asyncio
import random
from typing import Any

import pytest
from plyllm import LLMConfig

from plybench.analysis.positions import best_moves, decision_states, engine_at
from plybench.analysis.replay import build_replayer
from plybench.app import PlyBench
from plybench.common.enums import GameResults
from plybench.configs.player_config import PlayerConfig
from plybench.core.minimax import AVQ, load_or_solve, solve_game, solve_position
from plybench.games.state_bandit.state_bandit import StateBanditEngine, StateBanditGameParams
from plybench.player.simple.random_player import RandomParams, RandomPlayer

registry = PlyBench(LLMConfig()).registry
# x on 0 and 1, o on 3 and 4, x to move: 2 wins, 5 draws (it blocks o), the other moves lose
WIN_PATH = [0, 3, 1, 4]
GAME = "state_bandit:game=tic_tac_toe,path=0;3;1;4"


def test_game_string_round_trips():
    config = registry.game_config(GAME)
    assert config.to_string() == GAME
    assert config.params == StateBanditGameParams("tic_tac_toe", (0, 3, 1, 4))
    assert config.path == "state_bandit_tic_tac_toe_path_0_3_1_4"
    assert registry.game_config("state_bandit:").to_string() == "state_bandit:game=tic_tac_toe,path="
    assert registry.solvable("state_bandit")


@pytest.mark.parametrize("spec", ["state_bandit:game=tic_tac_toe,path=0;0", "state_bandit:game=tic_tac_toe,path=0;3;1;4;2", "state_bandit:game=state_bandit"])
def test_a_bad_path_or_game_is_refused(spec: str):
    # an illegal action, a path that ends the game, a state bandit of a state bandit
    with pytest.raises(ValueError):
        registry.build_engine(registry.game_config(spec))


def test_engine_is_at_the_state_with_the_path_in_the_history():
    engine = engine_at(registry, GAME, [])
    assert engine.game.state.history() == WIN_PATH
    # the prompt tells the moves as the game itself does
    observation = engine.game.get_observation(0)
    plain = engine_at(registry, "tic_tac_toe:", WIN_PATH).game.get_observation(0)
    assert str(observation) == str(plain)
    assert engine.game.state.legal_actions() == engine_at(registry, "tic_tac_toe:", WIN_PATH).game.state.legal_actions()


def test_one_move_ends_the_game_with_the_moves_value():
    engine = engine_at(registry, GAME, [2])
    assert engine.game.is_terminal()
    assert engine.game.state.returns() == [1.0, -1.0]
    assert engine_at(registry, GAME, [5]).game.state.returns() == [0.0, 0.0]
    assert engine_at(registry, GAME, [6]).game.state.returns() == [-1.0, 1.0]


def test_payoffs_equal_the_solved_values_of_the_inner_game_on_decision_states():
    states, cache = decision_states(registry, "tic_tac_toe:")
    for player, _, path in states[::40]:
        game = f"state_bandit:game=tic_tac_toe,path={';'.join(str(action) for action in path)}"
        state = engine_at(registry, game, []).game.state
        inner = cache[player, str(engine_at(registry, "tic_tac_toe:", path).game.state)]
        assert inner is not None
        solved = solve_game(engine_at(registry, game, []).game)[player, str(state)]
        assert solved is not None
        assert {action: solved.Q(action) for action in state.legal_actions()} == {action: inner.Q(action) for action in state.legal_actions()}
        assert solved.A() == inner.A() and solved.V() == inner.V()


def test_optimality_and_regret_come_from_the_values():
    engine = engine_at(registry, GAME, [])
    cache = load_or_solve(engine.game)
    avq = cache[0, str(engine.game.state)]
    assert avq is not None and avq.A() == [2] and avq.V() == 1.0
    _, _, numbers, best = best_moves(registry, GAME, [], cache)
    assert {numbers[name] for name in best} == {2}


def test_random_player_finishes_with_a_result_and_replay_rates_the_move():
    config = PlayerConfig("random", RandomParams.from_string(""))
    engine = registry.build_engine(registry.game_config(GAME))
    players = (RandomPlayer(config, "i"), RandomPlayer(config, "o"))
    tracker = asyncio.run(engine.play(players, seed=1))
    assert len(tracker.steps) == 1 and tracker.ending is not None
    assert tracker.ending.result in (GameResults.WIN, GameResults.DRAW, GameResults.LOSS)
    replayed = build_replayer(registry, registry.game_config(GAME)).replay_steps(tracker, config)
    assert len(replayed) == 1
    assert replayed[0].is_optimal == (tracker.steps[0].move == "C3R1") and replayed[0].regret in (0.0, 1.0, 2.0)


@pytest.mark.parametrize("key", ["nim", "inverse_nim", "story_nim", "modified_nim"])
def test_nim_games_are_state_bandits_with_the_inner_prompt(key: str):
    # nim engines build their game again at reset, from their instance
    inner = engine_at(registry, f"{key}:", [])
    first = inner.game.state.legal_actions()[0]
    path = [first, engine_at(registry, f"{key}:", [first]).game.state.legal_actions()[-1]]
    plain = engine_at(registry, f"{key}:", path)
    bandit = engine_at(registry, f"state_bandit:game={key},path={';'.join(map(str, path))}", [])
    assert bandit.game.state.history() == path
    assert str(bandit.game.get_observation(plain.game.state.current_player())) == str(plain.game.get_observation(plain.game.state.current_player()))
    assert bandit.prompt_adapter.head_prompt == plain.prompt_adapter.head_prompt
    # a second reset keeps the same game and state
    bandit.reset()
    assert bandit.game.state.history() == path


def test_a_game_that_samples_at_reset_is_refused():
    inner = registry.build_engine(registry.game_config("nim:sample=True,num_piles=4,max_pile_size=8,pile_sum=16,nim_start=winning"))
    config = registry.game_config("state_bandit:game=nim,path=0")
    with pytest.raises(ValueError, match="another game"):
        StateBanditEngine(config, inner, (0,)).reset()


def _connect_four_path(moves: int) -> list[int]:
    # a legal path of `moves` moves of Connect Four from a seeded random play (no win on the way)
    for seed in range(100):
        rng = random.Random(seed)
        state = engine_at(registry, "connect_four:", []).game.state
        path: list[int] = []
        while len(path) < moves and not state.is_terminal():
            action = rng.choice(state.legal_actions())
            state.apply_action(action)
            path.append(action)
        if not state.is_terminal():
            return path
    raise AssertionError("no path found")


def test_a_state_too_far_from_the_end_is_refused_at_once_and_a_late_one_is_solved():
    # 25 moves left: refused before any solve (the start of Connect Four would never finish); the fast search that Connect Four gets takes 24
    for path in ([], _connect_four_path(17)):
        with pytest.raises(ValueError, match="at most 24"):
            registry.build_engine(registry.game_config(f"state_bandit:game=connect_four,path={';'.join(map(str, path))}"))
    # 12 moves left: solved
    late = _connect_four_path(30)
    engine = engine_at(registry, f"state_bandit:game=connect_four,path={';'.join(map(str, late))}", [])
    assert engine.game.state.history() == late and engine.game.state.legal_actions()


def test_connect_four_values_come_from_the_fast_search_and_work_with_a_player_and_the_replay():
    # 22 moves left: more than the full solver takes, the payoff of each move is its value from solve_position
    path = _connect_four_path(20)
    game = f"state_bandit:game=connect_four,path={';'.join(map(str, path))}"
    inner = engine_at(registry, "connect_four:", path).game.state
    values = solve_position(inner)
    mover = inner.current_player()
    for action in inner.legal_actions():
        assert engine_at(registry, game, [action]).game.state.returns()[mover] == values.Q(action)
    config = PlayerConfig("random", RandomParams.from_string(""))
    engine = registry.build_engine(registry.game_config(game))
    tracker = asyncio.run(engine.play((RandomPlayer(config, "i"), RandomPlayer(config, "o")), seed=3))
    replayed = build_replayer(registry, registry.game_config(game)).replay_steps(tracker, config)
    played = engine.game.state.history()[-1]
    assert len(replayed) == 1
    assert replayed[0].regret == values.V() - values.Q(played) and replayed[0].is_optimal == (values.Q(played) == values.V())


def test_a_state_is_solved_once_per_process(monkeypatch: pytest.MonkeyPatch):
    # a run builds the game again for every sample: the values are solved once per state and solver, and every game has its own copy
    from plybench.games.state_bandit import spiel

    calls: list[int] = []
    real = spiel.solve_position

    def counted(state: Any, max_seconds: float | None = None) -> AVQ:
        calls.append(1)
        return real(state, max_seconds)

    monkeypatch.setattr(spiel, "solve_position", counted)
    path = ";".join(str(action) for action in _connect_four_path(24))
    config = registry.game_config(f"state_bandit:game=connect_four,path={path}")
    first = registry.build_engine(config).game.game
    second = registry.build_engine(config).game.game
    assert calls == [1] and first.values == second.values and first.values is not second.values
