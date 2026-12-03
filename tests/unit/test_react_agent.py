from cafe_assistant.application.agent.react import (
    MAX_OBSERVATION_CHARS,
    SAFE_STOP_MESSAGE,
    ReActAgent,
    StopReason,
)
from cafe_assistant.domain.errors import LLMResponseError, ToolExecutionError
from cafe_assistant.domain.models import FinalAnswer, Role, ToolCall
from tests.fakes import FakeGateway, ScriptedLLM


def search(query: str, id_: str = "c") -> ToolCall:
    return ToolCall("search_knowledge", {"query": query}, id=id_, thought=f"need {query}")


def agent(llm, gateway, **kw) -> ReActAgent:
    return ReActAgent(llm, gateway, "a test assistant", **kw)


async def test_multiple_dependent_calls_then_answer():
    llm = ScriptedLLM(search("terrace", "1"), search("allergies", "2"), FinalAnswer("done"))
    gateway = FakeGateway()
    result = await agent(llm, gateway).run("q")

    assert result.stop_reason is StopReason.ANSWERED and result.answer == "done"
    assert [c.arguments["query"] for c in gateway.invocations] == ["terrace", "allergies"]
    assert result.tool_calls == 2 and len(result.steps) == 3
    # history accumulates: the 3rd LLM call sees both observations
    roles = [m.role for m in llm.calls[2][0]]
    assert roles == [Role.SYSTEM, Role.USER] + [Role.ASSISTANT, Role.TOOL] * 2
    assert llm.calls[2][0][2].content == "need terrace"  # stated reason kept in history


async def test_stops_early_when_one_call_is_enough():
    llm = ScriptedLLM(search("hours"), FinalAnswer("9am"))
    result = await agent(llm, FakeGateway()).run("q")
    assert len(llm.calls) == 2 and result.tool_calls == 1


async def test_answers_without_any_tool():
    result = await agent(ScriptedLLM(FinalAnswer("hi")), FakeGateway()).run("hello")
    assert result.tool_calls == 0 and result.stop_reason is StopReason.ANSWERED


async def test_unknown_tool_is_not_executed_and_llm_is_told():
    llm = ScriptedLLM(ToolCall("drop_tables", {}, id="1"), FinalAnswer("ok"))
    gateway = FakeGateway()
    result = await agent(llm, gateway).run("q")
    assert gateway.invocations == []
    obs = result.steps[0].observation
    assert obs and obs.is_error and "search_knowledge" in obs.content  # lists what exists


async def test_invalid_arguments_rejected_before_execution():
    llm = ScriptedLLM(ToolCall("search_knowledge", {"query": 5}, id="1"), FinalAnswer("ok"))
    gateway = FakeGateway()
    result = await agent(llm, gateway).run("q")
    assert gateway.invocations == []
    assert result.steps[0].observation.is_error  # type: ignore[union-attr]


async def test_duplicate_call_is_blocked():
    llm = ScriptedLLM(search("x", "1"), search("x", "2"), FinalAnswer("ok"))
    gateway = FakeGateway()
    result = await agent(llm, gateway).run("q")
    assert len(gateway.invocations) == 1
    assert "already made" in result.steps[1].observation.content  # type: ignore[union-attr]


async def test_max_steps_returns_safe_message():
    llm = ScriptedLLM(*[search(f"q{i}", str(i)) for i in range(10)])
    result = await agent(llm, FakeGateway(), max_steps=3).run("q")
    assert result.stop_reason is StopReason.MAX_STEPS
    assert result.answer == SAFE_STOP_MESSAGE
    assert len(llm.calls) == 3


async def test_tool_failure_becomes_observation_and_loop_continues():
    llm = ScriptedLLM(search("x"), FinalAnswer("sorry"))
    gateway = FakeGateway(error=ToolExecutionError("boom"))
    result = await agent(llm, gateway).run("q")
    assert result.steps[0].observation.is_error  # type: ignore[union-attr]
    assert result.answer == "sorry"


async def test_malformed_llm_output_is_retried():
    llm = ScriptedLLM(LLMResponseError("bad json"), FinalAnswer("ok"))
    result = await agent(llm, FakeGateway()).run("q")
    assert result.answer == "ok" and len(llm.calls) == 2
    assert "invalid" in llm.calls[1][0][-1].content


async def test_long_observation_is_truncated():
    gateway = FakeGateway(reply="x" * (MAX_OBSERVATION_CHARS * 2))
    result = await agent(ScriptedLLM(search("x"), FinalAnswer("ok")), gateway).run("q")
    assert len(result.steps[0].observation.content) < MAX_OBSERVATION_CHARS + 50  # type: ignore[union-attr]


async def test_on_step_callback_sees_every_step():
    seen = []
    llm = ScriptedLLM(search("x"), FinalAnswer("ok"))
    await agent(llm, FakeGateway(), on_step=seen.append).run("q")
    assert [s.index for s in seen] == [1, 2]


async def test_forced_final_answer_when_budget_runs_out():
    llm = ScriptedLLM(search("a", "1"), search("b", "2"), FinalAnswer("best effort"))
    result = await agent(llm, FakeGateway(), max_steps=3).run("q")
    assert result.stop_reason is StopReason.ANSWERED_AT_LIMIT
    assert result.answer == "best effort"
    last_messages, last_tools = llm.calls[2]
    assert last_tools == [] and "last step" in last_messages[-1].content
