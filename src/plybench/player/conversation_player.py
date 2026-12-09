from __future__ import annotations

from dataclasses import dataclass
from itertools import takewhile
from typing import Any, cast

from plyllm import LLM, LLMCallError, LLMMessage, LLMResponse, LLMToolCall, LLMToolSpec, Provider, ToolChoice, options_to_string

from plybench.common.enums import MoveFailure, OutputStrategies
from plybench.configs.player_config import PlayerConfig
from plybench.core.game import TurnBasedGame
from plybench.core.interface import InterfaceAction, InterfaceObservation
from plybench.core.prompt_adapter import PromptAdapter
from plybench.player.llm_player import _MODEL_FAILURES, LLMParams, LLMPlayer
from plybench.player.output_strategies import build_output_strategy
from plybench.player.player import Player, PlayerIdentifier, PlayerOutput
from plybench.trackers.llm_call import LLMCall
from plybench.trackers.player_tracker import PlayerTracker
from plybench.trackers.step_data import StepData
from plybench.utils.seed import SEED_LIMIT

# the model plays by calling this tool, so no move is read from text. The argument is a free string: an illegal move stays a measurable failure
_MOVE = LLMToolSpec("move", "Play your move in the game.", {"type": "object", "properties": {"action": {"type": "string"}}, "required": ["action"]})
_INSTRUCTION = "To play, call the `move` tool with your move. Do not write the move in text."
_NUDGE = "Call the `move` tool to play your move."
_IGNORED = "Not played: only one move is played per turn."
# an answer without a tool call is followed by a reminder once; a second miss is a failed move
_NUDGES = 1


_CHOICES: tuple[ToolChoice, ...] = ("required", "auto")
# the window slot may end in ",noreasoning": the earlier reasoning of the model is not sent back. Only where a message can be sent without it: the Chat Completions clients,
# where it is a field of its own. Gemini, OpenAI and Claude need it with a function call (a signature, an encrypted item, a thinking block)
_NO_REASONING = "noreasoning"
_REASONING_OPTIONAL = (Provider.VLLM, Provider.OLLAMA)


@dataclass(frozen=True, eq=True)
class ConversationParams(LLMParams):
    # the number of past moves the conversation keeps; None keeps the whole game
    window: int | None = None
    # "required" forces a call of the tool (some providers accept it only without thinking, and a forced call may skip the model's thinking); "auto" lets the model answer in text
    tool_choice: ToolChoice = "required"
    # whether the earlier reasoning of the model goes back in the history, where the provider lets it be left out (an ablation: the same conversation without the model's own thoughts)
    reasoning: bool = True

    @classmethod
    def from_string(cls, params_string: str) -> ConversationParams:
        # format: <observation>:<window>:<choice>:<provider>:<model>[:<options>], the window a number of moves or "all", optionally followed by ",noreasoning",
        # the choice "required" or "auto"
        parts = params_string.split(":", 3)
        if len(parts) < 4:
            raise ValueError(f"Invalid conversation params: {params_string!r} (need observation:window:choice:provider:model[:options])")
        observation, window_slot, choice, rest = parts
        window, *flags = window_slot.split(",")
        if window != "all" and (not window.isdigit() or int(window) < 1):
            raise ValueError(f"Invalid window {window!r} in {params_string!r}: a number of moves, at least 1, or 'all'")
        if flags not in ([], [_NO_REASONING]):
            raise ValueError(f"Invalid window slot {window_slot!r} in {params_string!r}: the window, optionally followed by ',{_NO_REASONING}'")
        if choice not in _CHOICES:
            raise ValueError(f"Invalid tool choice {choice!r} in {params_string!r}: one of {', '.join(_CHOICES)}")
        # the output strategy only normalizes the move, as LLMPlayer does, so it is fixed; the rest is read as an LLMPlayer's params
        base = super().from_string(f"{observation}:{OutputStrategies.TEXT.value}:{rest}")
        reasoning = not flags
        if not reasoning and base.model.provider not in _REASONING_OPTIONAL:
            raise ValueError(
                f"{_NO_REASONING} is only for {', '.join(p.value for p in _REASONING_OPTIONAL)}: {base.model.provider.value} needs the model's reasoning back with its tool calls"
            )
        return cls(base.observation_type, base.output_strategy, base.model, None if window == "all" else int(window), cast(ToolChoice, choice), reasoning)

    def to_string(self) -> str:
        window = self._window_name + ("" if self.reasoning else f",{_NO_REASONING}")
        return f"{self.observation_type.value}:{window}:{self.tool_choice}:{self.model.provider.value}:{self.model.model_name}:{options_to_string(self.model.options)}"

    @property
    def _window_name(self) -> str:
        return "all" if self.window is None else str(self.window)

    @property
    def path_suffix(self) -> str:
        options = options_to_string(self.model.options).replace("=", "_").replace(",", "_")
        head = f"{self.observation_type.value}_w{self._window_name}{'' if self.reasoning else '_' + _NO_REASONING}_{self.tool_choice}_{self.model.provider.value}_{self.model.model_name}"
        return f"{head}_{options}" if options else head


class ConversationLLMPlayer(Player):
    # one game as one conversation: the rules in the system message, each observation a turn (the result of the last move's tool call), each move a tool call.
    # The engine keeps the game loop and the player keeps the messages between its moves, so a game is built fresh like any other player's
    def __init__(self, player_config: PlayerConfig, llm: LLM, identifier: PlayerIdentifier) -> None:
        super().__init__(player_config, identifier)
        self._params = cast(ConversationParams, player_config.params)
        self._llm = llm
        # reads the move as LLMPlayer does (the angle brackets are added or removed), so the two players accept the same answers
        self._output_strategy = build_output_strategy(OutputStrategies.TEXT)
        self._prompt_adapter: PromptAdapter | None = None
        # the messages each move added (its turn, any reminders, the model's answer), oldest first
        self._moves: list[list[LLMMessage]] = []
        # the calls of the last answer, whose results the next turn carries
        self._pending: tuple[LLMToolCall, ...] = ()

    def initialize_policy(self, game: TurnBasedGame, prompt_adapter_template: PromptAdapter) -> None:
        self._prompt_adapter = prompt_adapter_template.for_observation_type(self._params.observation_type)
        self._moves = []
        self._pending = ()

    def _system(self, prompt_adapter: PromptAdapter) -> LLMMessage:
        # the rules are in the system message, so they stay when the window drops the first turns
        assert prompt_adapter.head_prompt is not None, "the game's rules are set when the engine resets the game"
        return LLMMessage.system(f"{prompt_adapter.system_prompt}\n\n{prompt_adapter.head_prompt}\n\n{_INSTRUCTION}")

    def _history(self) -> tuple[list[LLMMessage], int]:
        window = self._params.window
        moves = list(self._moves if window is None else self._moves[-window:])
        if len(moves) < len(self._moves):
            # the call the first turn's result answers was dropped, so the result becomes a turn of the user's (the notices of ignored calls go with it)
            first = moves[0]
            leading = len(list(takewhile(lambda message: message.role == "tool", first)))
            if leading:
                moves[0] = [LLMMessage.user(first[0].content), *first[leading:]]
        return [message for move in moves for message in move], len(moves)

    def _turn(self, text: str) -> list[LLMMessage]:
        if not self._pending:
            return [LLMMessage.user(text)]
        first, *ignored = self._pending
        # every call of the last answer gets a result, in order; only the first call was played
        return [LLMMessage.tool(first.name, text, first.id), *(LLMMessage.tool(call.name, _IGNORED, call.id) for call in ignored)]

    async def __call__(self, game: TurnBasedGame, observation: InterfaceObservation, legal_moves: list[InterfaceAction]) -> PlayerOutput:
        prompt_adapter = self._prompt_adapter
        assert prompt_adapter is not None, "Prompt adapter not initialized; call initialize_policy first"
        system = self._system(prompt_adapter)
        text = f"{prompt_adapter.observation_prompt(prompt_adapter.format_observation(observation))}\n\n{prompt_adapter.legal_moves_prompt(prompt_adapter.format_legal_actions(legal_moves))}"
        history, sent_moves = self._history()
        turn = self._turn(text)

        added: list[LLMMessage] = []
        # what each call of this move added to the conversation, for its record
        calls: list[tuple[list[LLMMessage], LLMResponse]] = []
        # the answers that called no tool
        misses: list[str] = []
        failed: tuple[MoveFailure, str] | None = None
        response: LLMResponse | None = None
        for attempt in range(1 + _NUDGES):
            # one seed per call, drawn from the player's seeded stream; an unseeded game sends none
            seed = int(self.rng.integers(SEED_LIMIT)) if self.seeded else None
            new = turn if attempt == 0 else added[-2:]
            try:
                response = await self._llm.generate(self._params.model, system, [*history, *turn, *added], tools=[_MOVE], tool_choice=self._params.tool_choice, seed=seed)
            except LLMCallError as error:
                # an answer that arrived but cannot be played is the model's move, recorded as a failure, as LLMPlayer records it; transport failures raise
                failure, answer = _MODEL_FAILURES.get(error.kind), error.response
                if failure is None or answer is None:
                    raise
                response, failed = answer, (failure, str(error))
                calls.append((new, answer))
                break
            calls.append((new, response))
            if response.tool_calls:
                break
            # no tool call: the empty or text answer stays in the conversation, followed by a reminder
            misses.append(response.output_text)
            if attempt < _NUDGES:
                added += [LLMMessage.assistant(response.output_text), LLMMessage.user(_NUDGE)]
        assert response is not None

        action: InterfaceAction | None = None
        extracted: str | None = None
        call = response.tool_calls[0] if response.tool_calls and failed is None else None
        if failed is not None:
            failure, detail = failed
        elif call is None:
            failure, detail = MoveFailure.MALFORMED, response.output_text
        else:
            argument = call.arguments.get("action")
            extracted = self._output_strategy.extract(argument).action if isinstance(argument, str) else None
            action = prompt_adapter.lookup_move(legal_moves, extracted)
            failure, detail = (None, "") if action is not None else (MoveFailure.ILLEGAL, extracted if extracted is not None else str(argument))

        first_move = not self._moves
        output = LLMPlayer._player_output(response, self._params.model, action, failure, detail, system, [*turn, *added], extracted, [])
        # the rules are recorded with the first move only, and each move records only the turn it added, so a game's records stay linear in its length
        output.system_message = system.content if first_move else ""
        if len(calls) > 1:
            # a move of several calls records each of them, and its token fields are their totals (PlayerOutput.add_call)
            output.input_tokens = output.output_tokens = output.reasoning_tokens = None
            for messages, each in calls:
                output.add_call(LLMCall.from_response("actor", self._params.model, system, messages, each))
        output.data = {
            "conversation": {
                "move": len(self._moves) + 1,
                "window": self._params.window,
                "reasoning": self._params.reasoning,
                "sent_moves": sent_moves,
                "tool_call": {"name": call.name, "arguments": call.arguments, "id": call.id} if call is not None else None,
                "ignored_calls": len(response.tool_calls) - 1 if call is not None else 0,
                "no_call_answers": misses,
            }
        }

        self._moves.append([*turn, *added, LLMMessage.assistant(response.output_text, response.tool_calls, response.raw if self._params.reasoning else None)])
        self._pending = response.tool_calls
        return output

    def format_llm_output(self, player_output: PlayerOutput) -> str:
        return player_output.reasoning_trace


class ConversationPlayerTracker(PlayerTracker):
    def record(self, player_output: PlayerOutput) -> dict[str, Any]:
        return StepData.from_output(player_output, **(player_output.data or {})).to_dict()
