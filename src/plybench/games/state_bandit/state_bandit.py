from __future__ import annotations

from dataclasses import dataclass

from plybench.configs.game_config import GameConfig
from plybench.configs.game_params import GameParams
from plybench.core.engine import TurnBasedEngine
from plybench.core.game import TurnBasedGame
from plybench.games.state_bandit.spiel import GAME_NAME, format_path, parse_path
from plybench.registry import Registry
from plybench.utils.text import extract_params

_DEFAULT_GAME = "tic_tac_toe"


@dataclass(frozen=True, eq=True)
class StateBanditGameParams(GameParams):
    # the registered game (with its default params) and the actions from its start to the state
    game: str = _DEFAULT_GAME
    path: tuple[int, ...] = ()

    @classmethod
    def from_string(cls, params_string: str) -> StateBanditGameParams:
        params = extract_params(params_string)
        if "game" in params and params["game"] == "state_bandit":
            raise ValueError("A state bandit cannot be built on a state bandit")
        return cls(game=params.get("game", _DEFAULT_GAME), path=tuple(parse_path(params.get("path", ""))))

    def to_string(self) -> str:
        return f"game={self.game},path={format_path(self.path)}"

    @property
    def path_suffix(self) -> str:
        return f"{self.game}_path_{'_'.join(str(action) for action in self.path) or 'start'}"


class StateBanditGame(TurnBasedGame):
    def __init__(self, inner: TurnBasedGame, path: tuple[int, ...], solver: str = "full") -> None:
        # the inner game with its OpenSpiel params, so the game string is all a record needs to rebuild the game (the solver follows from the inner game)
        super().__init__(game_type=GAME_NAME, game_name=GAME_NAME, params={"game": {"name": inner.game_name, **inner.params}, "path": format_path(path), "solver": solver})

    def reset(self) -> None:
        # the path is part of the history, so the prompt tells the moves that led to the state; the OpenSpiel game starts at the inner game's start
        super().reset()
        for action in parse_path(str(self.params["path"])):
            self.state.apply_action(action)


class StateBanditEngine(TurnBasedEngine):
    # the inner game's engine (its prompt, actions and observations) on the state bandit's game. A reset is the inner engine's own, which may build its game again
    # (nim does, from its instance); the state bandit's game is kept, so the state is solved once
    def __init__(self, game_config: GameConfig, inner: TurnBasedEngine, path: tuple[int, ...], solver: str = "full") -> None:
        super().__init__(game_config, StateBanditGame(inner.game, path, solver), inner.interface_transformer, inner.prompt_adapter, inner.action_class, inner.observation_class)
        self.inner = inner
        self.inner_game = (inner.game.game_name, inner.game.params)

    def reset(self) -> None:
        self.inner.reset()
        # an engine that samples its instance at reset (nim with sample=True) is another game each time, and the path fits only one
        if (self.inner.game.game_name, self.inner.game.params) != self.inner_game:
            raise ValueError(f"The engine of {self.inner.game_type} builds another game at each reset, so it cannot be a state bandit")
        self.game.reset()


def build_state_bandit(registry: Registry, game_config: GameConfig) -> TurnBasedEngine:
    params = game_config.params
    assert isinstance(params, StateBanditGameParams)
    # a game that can be solved from its start is solved in full below the state; a game that cannot (Connect Four) by the fast search, which takes later states
    solver = "full" if registry.solvable(params.game) else "fast"
    engine = StateBanditEngine(game_config, registry.build_engine(registry.game_config(f"{params.game}:")), params.path, solver)
    # the inner engine's first reset shows at once whether its game is the same each time
    engine.reset()
    return engine
