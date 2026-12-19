from __future__ import annotations

from collections.abc import Iterable
from typing import Any, cast

import numpy as np
import pyspiel as sp

from plybench.core.game import TurnBasedState
from plybench.core.minimax import solve_from, solve_position

# A state of a two-player zero-sum game with perfect information as a one-move game: the actions of `path` are played first (each is the only legal action
# of its step, so they are in the history and the prompt shows them as it does in the game itself), then the player to move chooses one move of the inner
# game, and the game ends with that move's value under best play as the payoff: +1 a win, 0 a draw, -1 a loss for the mover (the solver's Q), and the
# opposite for the other player. The solved values are read from the inner game below the state, so a game too big to solve from its start works for a state
# near its end.
#
# Params:
# - game: the inner OpenSpiel game, as a nested game parameter: its `name` and its own parameters.
# - path: the actions that reach the state, separated by `;` (empty: the start of the inner game).
# - solver: how the values are solved, "full" (solve_from: a full tree for every state below, for a game that can be solved from its start) or "fast"
#   (solve_position: alpha-beta, for a game that cannot). The engine sets it from the inner game's `solvable`; it is not a part of the game string.

GAME_NAME = "state_bandit"

# the most moves the inner game may still have after the path (its longest game minus the path), by solver: the values are solved below the state, and the cost
# grows with the moves left. Full: a state held for every position below, Connect Four from 22 moves played (20 left) took 12 to 110 s and 300 MB on MCTS positions.
# Fast: Connect Four with 24 left took a median of 0.5 s and at most 5 s on MCTS positions (4% of positions of random play took over 10 s)
MAX_MOVES_LEFT = {"full": 20, "fast": 24}
# the solved values of the states built so far, by inner game, path and solver
_SOLVED: dict[tuple[str, tuple[int, ...], str], dict[int, float]] = {}
_DEFAULT_PARAMS = {"game": {"name": "tic_tac_toe"}, "path": "", "solver": "full"}

_GAME_TYPE = sp.GameType(
    short_name=GAME_NAME,
    long_name="State bandit",
    dynamics=sp.GameType.Dynamics.SEQUENTIAL,
    chance_mode=sp.GameType.ChanceMode.DETERMINISTIC,
    information=sp.GameType.Information.PERFECT_INFORMATION,
    utility=sp.GameType.Utility.ZERO_SUM,
    reward_model=sp.GameType.RewardModel.TERMINAL,
    max_num_players=2,
    min_num_players=2,
    provides_information_state_string=True,
    provides_information_state_tensor=False,
    provides_observation_string=True,
    provides_observation_tensor=False,
    parameter_specification=_DEFAULT_PARAMS,
)


def parse_path(value: str) -> list[int]:
    return [int(part) for part in value.split(";") if part]


def format_path(path: Iterable[int]) -> str:
    return ";".join(str(action) for action in path)


class StateBanditSpielGame(sp.Game):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        params = {**_DEFAULT_PARAMS, **(params or {})}

        inner = dict(params["game"])
        self.inner = sp.load_game(inner.pop("name"), inner)
        inner_type = self.inner.get_type()
        if inner_type.information != sp.GameType.Information.PERFECT_INFORMATION or self.inner.num_players() != 2 or inner_type.utility != sp.GameType.Utility.ZERO_SUM:
            raise ValueError(f"A state bandit needs a two-player zero-sum game with perfect information, not {params['game']['name']}")

        self.path = parse_path(str(params["path"]))
        state = self.inner.new_initial_state()
        for action in self.path:
            if state.is_terminal() or action not in state.legal_actions():
                raise ValueError(f"The path {params['path']!r} is not a legal sequence of actions of {params['game']['name']}")
            state.apply_action(action)
        if state.is_terminal():
            raise ValueError(f"The path {params['path']!r} ends the game {params['game']['name']}: there is no move to make")

        solver = str(params["solver"])
        if solver not in MAX_MOVES_LEFT:
            raise ValueError(f"The solver of a state bandit is one of {sorted(MAX_MOVES_LEFT)}, not {solver!r}")
        moves_left = self.inner.max_game_length() - len(self.path)
        if moves_left > MAX_MOVES_LEFT[solver]:
            raise ValueError(
                f"The game {params['game']['name']} can last {moves_left} moves after the path, and a state bandit solves at most {MAX_MOVES_LEFT[solver]}: give a longer path"
            )

        # the mover and the value of each of its moves from its side, solved once per state of a process (a run builds the game again for every sample)
        self.mover = state.current_player()
        key = (str(self.inner), tuple(self.path), solver)
        if key not in _SOLVED:
            if solver == "fast":
                entry = solve_position(state)
            else:
                entry = solve_from(state)[self.mover, TurnBasedState.get_observation(state, self.mover).state]
            assert entry is not None, f"no solved value for the state at {params['path']!r}"
            _SOLVED[key] = {action: entry.Q(action) for action in state.legal_actions()}
        self.values = dict(_SOLVED[key])

        super().__init__(
            _GAME_TYPE,
            sp.GameInfo(
                num_distinct_actions=self.inner.num_distinct_actions(),
                max_chance_outcomes=0,
                num_players=2,
                min_utility=self.inner.min_utility(),
                max_utility=self.inner.max_utility(),
                utility_sum=0.0,
                max_game_length=len(self.path) + 1,
            ),
            params,
        )

    def new_initial_state(self) -> StateBanditSpielState:
        return StateBanditSpielState(self)

    def make_py_observer(self, iig_obs_type: Any = None, params: Any = None) -> StateBanditObserver:
        return StateBanditObserver()


class StateBanditSpielState(sp.State):
    def __init__(self, game: StateBanditSpielGame) -> None:
        super().__init__(game)
        # the actions played so far: the path, then the one move; the inner state is rebuilt from them, since the state's attributes are pickled on a clone
        self.actions: list[int] = []

    def _game(self) -> StateBanditSpielGame:
        return cast(StateBanditSpielGame, self.get_game())

    def inner_state(self) -> sp.State:
        state = self._game().inner.new_initial_state()
        for action in self.actions:
            state.apply_action(action)
        return state

    def current_player(self) -> int:
        if self.is_terminal():
            return sp.PlayerId.TERMINAL
        return self.inner_state().current_player()

    def _legal_actions(self, player: int) -> list[int]:
        game = self._game()
        # a step of the path has its action as the only one
        if len(self.actions) < len(game.path):
            return [game.path[len(self.actions)]]
        return self.inner_state().legal_actions(player)

    def _apply_action(self, action: int) -> None:
        self.actions.append(action)

    def _action_to_string(self, player: int, action: int) -> str:
        return self.inner_state().action_to_string(player, action)

    def is_terminal(self) -> bool:
        return len(self.actions) > len(self._game().path)

    def returns(self) -> list[float]:
        if not self.is_terminal():
            return [0.0, 0.0]
        game = self._game()
        payoff = [0.0, 0.0]
        payoff[game.mover] = game.values[self.actions[-1]]
        payoff[1 - game.mover] = -payoff[game.mover]
        return payoff

    def rewards(self) -> list[float]:
        # the payoff comes at the end only
        return self.returns()

    def __str__(self) -> str:
        return str(self.inner_state())


class StateBanditObserver:
    # the inner game's observation string, which has perfect information
    def __init__(self) -> None:
        self.tensor = np.zeros(0, np.float32)
        self.dict: dict[str, Any] = {}

    def set_from(self, state: StateBanditSpielState, player: int) -> None:
        pass

    def string_from(self, state: StateBanditSpielState, player: int) -> str:
        return state.inner_state().observation_string(player)


sp.register_game(_GAME_TYPE, StateBanditSpielGame)
