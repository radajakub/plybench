"""The conversation player: one game as one conversation with the move as a tool call. A scripted LLM stands in for the model, so nothing is sent."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence

import pytest
from plyllm import FailureKind, LLMCallError, LLMConfig, LLMMessage, LLMResponse, LLMTokens, LLMToolCall, Provider
from plyllm.response import OutputText

from plybench.app import PlyBench
from plybench.common.enums import GameResults, MoveFailure
from plybench.player.conversation_player import ConversationLLMPlayer, ConversationParams
from plybench.trackers.game_tracker import GameStep

registry = PlyBench(LLMConfig()).registry
CONFIG = "llmc:state:all:required:gemini:gemini-3.5-flash-lite:thinking_enabled=True,reasoning_effort=low"


def _response(calls: Sequence[LLMToolCall] = (), text: str = "") -> LLMResponse:
    tokens = LLMTokens(input_tokens=10, output_tokens=5, reasoning_tokens=2)
    raw = {"parts": [{"calls": len(calls)}]} if calls else None
    return LLMResponse(Provider.GEMINI, "gemini-3.5-flash-lite", tokens, [OutputText([text])], text, tool_calls=tuple(calls), raw=raw)


class _ScriptedLLM:
    # answers each call from the function `script(call_number, messages)`; keeps what it was sent
    def __init__(self, script: Callable[[int, list[LLMMessage]], LLMResponse | Exception]) -> None:
        self.script = script
        self.sent: list[dict] = []

    async def generate(self, model, system, messages, output_schema=None, seed=None, tools=(), tool_choice="auto") -> LLMResponse:
        self.sent.append(dict(system=system, messages=list(messages), tools=list(tools), tool_choice=tool_choice, seed=seed))
        answer = self.script(len(self.sent), list(messages))
        if isinstance(answer, Exception):
            raise answer
        return answer


def _conversation(step: GameStep) -> dict:
    assert step.data is not None
    return step.data["conversation"]


def _first_legal(messages: list[LLMMessage], strip: bool = False) -> str:
    # the first legal move named in the last message that lists them (after a reminder, the last message is the reminder)
    text = next(message.content for message in reversed(messages) if "legal moves are: " in message.content)
    legal = text.split("legal moves are: ")[1].split(", ")[0].rstrip(".")
    return legal.strip("<>") if strip else legal


def _plays_first_legal(strip: bool = False) -> Callable[[int, list[LLMMessage]], LLMResponse]:
    return lambda number, messages: _response([LLMToolCall("move", {"action": _first_legal(messages, strip)}, f"c{number}")])


def _play(llm: _ScriptedLLM, config: str = CONFIG, opponent: str = "random:distribution=uniform", seed: int = 1):
    engine = registry.build_engine(registry.game_config("tic_tac_toe:"))
    player = ConversationLLMPlayer(registry.player_config(config), llm, "i")  # type: ignore[arg-type]
    other = registry.build_player(engine.game, registry.player_config(opponent), "o")
    return player, asyncio.run(engine.play((player, other), seed=seed))


def test_params_round_trip_and_a_window_is_a_number_of_moves_or_all():
    for config in (CONFIG, "llmc:actions:5:auto:openai:gpt-5.4:"):
        assert registry.player_config(config).to_string() == config
    assert registry.player_config(CONFIG).params.window is None  # type: ignore[attr-defined]
    assert registry.player_config("llmc:actions:5:auto:openai:gpt-5.4:").params.window == 5  # type: ignore[attr-defined]
    assert registry.player_config(CONFIG).path != registry.player_config("llmc:state:3:required:gemini:gemini-3.5-flash-lite:thinking_enabled=True,reasoning_effort=low").path
    for bad in ("llmc:state:0:auto:openai:gpt-5.4:", "llmc:state:many:auto:openai:gpt-5.4:", "llmc:state:all:auto", "llmc:state:all:sometimes:openai:gpt-5.4:"):
        with pytest.raises(ValueError):
            registry.player_config(bad)


def test_the_tool_choice_is_part_of_the_config_and_is_what_the_calls_ask_for():
    config = CONFIG.replace(":required:", ":auto:")
    assert registry.player_config(config).params.tool_choice == "auto"  # type: ignore[attr-defined]
    for choice, text in (("auto", CONFIG.replace(":required:", ":auto:")), ("required", CONFIG)):
        llm = _ScriptedLLM(_plays_first_legal())
        _play(llm, text)
        assert {sent["tool_choice"] for sent in llm.sent} == {choice}


def test_the_conversation_player_is_a_registered_llm_player_for_the_analyses():
    from plybench.player.llm_player import LLMParams

    assert "llmc" in registry.player_keys()
    params = registry.player_config(CONFIG).params
    assert isinstance(params, ConversationParams) and isinstance(params, LLMParams) and params.model.model_name == "gemini-3.5-flash-lite"


def test_a_game_is_one_conversation_with_the_rules_in_the_system_message_and_tool_results_as_turns():
    llm = _ScriptedLLM(_plays_first_legal())
    player, tracker = _play(llm)
    assert tracker.ending is not None and tracker.ending.result in (GameResults.WIN, GameResults.LOSS, GameResults.DRAW)

    first = llm.sent[0]
    assert "Tic Tac Toe" in first["system"].content and "`move` tool" in first["system"].content
    assert [m.role for m in first["messages"]] == ["user"] and "Tic Tac Toe" not in first["messages"][0].content
    assert [tool.name for tool in first["tools"]] == ["move"] and first["tool_choice"] == "required"

    # each call carries the whole game so far: user, then (assistant call, tool result) for each move
    for number, sent in enumerate(llm.sent, start=1):
        roles = [m.role for m in sent["messages"]]
        assert roles == ["user"] + ["assistant", "tool"] * (number - 1)
    last = llm.sent[-1]["messages"]
    assert last[-1].tool_name == "move" and last[-1].tool_call_id == f"c{len(llm.sent) - 1}"
    assert last[-2].tool_calls[0].id == f"c{len(llm.sent) - 1}" and last[-2].raw is not None
    # the observation is a tool result with the new positions and the legal moves
    assert "legal moves are" in last[-1].content and "opponent has positions" in last[-1].content


def test_a_move_without_the_angle_brackets_is_played_as_llm_player_plays_it():
    llm = _ScriptedLLM(_plays_first_legal(strip=True))
    _, tracker = _play(llm)
    assert all(step.move.startswith("<") for step in tracker.steps if step.input_tokens is not None)
    assert tracker.ending is not None and tracker.ending.result is not GameResults.MY_FAIL


def test_an_illegal_move_is_a_failed_move_that_ends_the_game():
    llm = _ScriptedLLM(lambda number, messages: _response([LLMToolCall("move", {"action": "C9R9"}, "c")]))
    _, tracker = _play(llm)
    assert tracker.ending is not None and tracker.ending.result is GameResults.MY_FAIL
    assert len(llm.sent) == 1
    assert tracker.steps[0].move == MoveFailure.ILLEGAL.to_move("<C9R9>")


def test_an_answer_without_a_tool_call_is_followed_by_one_reminder_then_a_failed_move():
    llm = _ScriptedLLM(lambda number, messages: _response(text="I think C1R1"))
    _, tracker = _play(llm)
    assert len(llm.sent) == 2
    second = llm.sent[1]["messages"]
    assert [m.role for m in second] == ["user", "assistant", "user"] and "`move` tool" in second[-1].content
    assert tracker.ending is not None and tracker.ending.result is GameResults.MY_FAIL
    step = tracker.steps[0]
    assert _conversation(step)["no_call_answers"] == ["I think C1R1", "I think C1R1"]
    # a move of two calls records both and its tokens are their totals
    assert [len(step.calls), step.input_tokens, step.output_tokens] == [2, 20, 10]


def test_a_reminder_that_works_keeps_the_missed_answer_in_the_conversation():
    llm = _ScriptedLLM(lambda number, messages: _response(text="hmm") if number == 1 else _plays_first_legal()(number, messages))
    player, tracker = _play(llm)
    assert _conversation(tracker.steps[0])["no_call_answers"] == ["hmm"]
    # the next move still sees the reminder pair before the answer that played
    third = llm.sent[2]["messages"]
    assert [m.role for m in third][:5] == ["user", "assistant", "user", "assistant", "tool"]


def test_a_refusal_is_a_failed_move_like_llm_player_records_it():
    error = LLMCallError(FailureKind.REFUSAL, "no", _response(text="cannot"))
    _, tracker = _play(_ScriptedLLM(lambda number, messages: error))
    assert tracker.ending is not None and tracker.ending.result is GameResults.MY_FAIL
    assert MoveFailure.from_move(tracker.steps[0].move) is MoveFailure.REFUSAL


def test_arguments_the_provider_could_not_parse_are_a_malformed_move():
    error = LLMCallError(FailureKind.UNPARSEABLE, "not a JSON object", _response(text="I play C1R1"))
    _, tracker = _play(_ScriptedLLM(lambda number, messages: error))
    assert tracker.ending is not None and tracker.ending.result is GameResults.MY_FAIL
    assert MoveFailure.from_move(tracker.steps[0].move) is MoveFailure.MALFORMED


def test_a_transport_failure_raises():
    with pytest.raises(LLMCallError):
        _play(_ScriptedLLM(lambda number, messages: LLMCallError(FailureKind.TIMEOUT, "slow")))


def test_the_window_keeps_the_last_moves_and_turns_the_first_result_into_a_user_turn():
    llm = _ScriptedLLM(_plays_first_legal())
    _play(llm, "llmc:state:1:required:gemini:gemini-3.5-flash-lite:thinking_enabled=True,reasoning_effort=low")
    assert len(llm.sent) >= 3
    for number, sent in enumerate(llm.sent[1:], start=2):
        roles = [m.role for m in sent["messages"]]
        # one past move kept (its call, with the turn it answered as a user turn), then the new result
        assert roles == ["user", "assistant", "tool"], (number, roles)
        assert sent["messages"][0].content != sent["messages"][-1].content
    assert llm.sent[-1]["system"].content == llm.sent[0]["system"].content


def test_a_second_call_in_one_answer_is_not_played_and_gets_a_result_so_the_conversation_stays_valid():
    def two(number: int, messages: list[LLMMessage]) -> LLMResponse:
        return _response([LLMToolCall("move", {"action": _first_legal(messages)}, f"a{number}"), LLMToolCall("move", {"action": "C9R9"}, f"b{number}")])

    llm = _ScriptedLLM(two)
    _, tracker = _play(llm)
    assert tracker.ending is not None and tracker.ending.result is not GameResults.MY_FAIL
    results = [m for m in llm.sent[1]["messages"] if m.role == "tool"]
    assert [(m.tool_call_id, m.content == "Not played: only one move is played per turn.") for m in results] == [("a1", False), ("b1", True)]
    assert _conversation(tracker.steps[0])["ignored_calls"] == 1


def test_a_game_records_its_rules_once_each_move_its_new_turn_and_the_tool_call():
    llm = _ScriptedLLM(_plays_first_legal())
    _, tracker = _play(llm)
    mine = [step for step in tracker.steps if step.input_tokens is not None]
    assert mine[0].move.startswith("<") and len(mine) == len(llm.sent)
    conversation = [_conversation(step) for step in mine]
    assert [entry["move"] for entry in conversation] == list(range(1, len(mine) + 1))
    assert all(entry["tool_call"]["name"] == "move" for entry in conversation)
    assert all(entry["window"] is None and entry["sent_moves"] == index for index, entry in enumerate(conversation))
    # the seed of each call is unset in an unseeded game and set in a seeded one
    assert all(sent["seed"] is not None for sent in llm.sent)


def test_a_player_forgets_the_game_when_the_next_one_starts():
    llm = _ScriptedLLM(_plays_first_legal())
    player, _ = _play(llm)
    count = len(llm.sent)
    engine = registry.build_engine(registry.game_config("tic_tac_toe:"))
    other = registry.build_player(engine.game, registry.player_config("random:distribution=uniform"), "o")
    asyncio.run(engine.play((player, other), seed=2))
    assert [m.role for m in llm.sent[count]["messages"]] == ["user"]


VLLM = "llmc:state:all:auto:vllm:qwen-3.8-27b-fp8-tools:thinking_enabled=True,reasoning_effort=low"


def test_noreasoning_is_part_of_the_window_slot_and_of_the_name():
    config = registry.player_config(VLLM.replace(":all:", ":all,noreasoning:"))
    assert config.params.reasoning is False and config.params.window is None  # type: ignore[attr-defined]
    assert config.to_string() == VLLM.replace(":all:", ":all,noreasoning:")
    five = registry.player_config(VLLM.replace(":all:", ":5,noreasoning:"))
    assert five.params.window == 5 and five.to_string() == VLLM.replace(":all:", ":5,noreasoning:")  # type: ignore[attr-defined]
    assert registry.player_config(VLLM).params.reasoning is True  # type: ignore[attr-defined]
    assert len({registry.player_config(VLLM).path, config.path, five.path}) == 3


@pytest.mark.parametrize("bad", ["all,reasoning", "all,noreasoning,x", "0,noreasoning", ",noreasoning"])
def test_a_window_slot_with_anything_else_is_refused(bad: str):
    with pytest.raises(ValueError):
        registry.player_config(VLLM.replace(":all:", f":{bad}:"))


@pytest.mark.parametrize("provider_model", ["gemini:gemini-3.5-flash-lite", "openai:gpt-6-luna", "claude:claude-haiku-5.5", "mistral:mistral-small-4"])
def test_noreasoning_is_refused_where_the_provider_needs_the_reasoning_back_with_its_calls(provider_model: str):
    with pytest.raises(ValueError, match="noreasoning is only for vllm, ollama"):
        registry.player_config(f"llmc:state:all,noreasoning:auto:{provider_model}:thinking_enabled=True")


def _with_reasoning(number: int, messages: list[LLMMessage]) -> LLMResponse:
    # an open-weight answer: a call, and the reasoning kept with it for the replay
    response = _plays_first_legal()(number, messages)
    return LLMResponse(
        response.provider, response.model_string, response.tokens, response.items, response.output_text, tool_calls=response.tool_calls, raw={"reasoning": f"thought {number}"}
    )


def test_the_reasoning_of_earlier_moves_goes_back_by_default_and_is_left_out_with_noreasoning():
    for config, expected in ((VLLM, ["thought 1", "thought 2"]), (VLLM.replace(":all:", ":all,noreasoning:"), [None, None])):
        llm = _ScriptedLLM(_with_reasoning)
        _, tracker = _play(llm, config)
        history = llm.sent[2]["messages"]  # the third call: after two answers
        assert [m.raw["reasoning"] if m.raw else None for m in history if m.role == "assistant"] == expected
        # each step says which it was
        mine = [step for step in tracker.steps if step.input_tokens is not None]
        assert mine and all(_conversation(step)["reasoning"] is (config == VLLM) for step in mine)
