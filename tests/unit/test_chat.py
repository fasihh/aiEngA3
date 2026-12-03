from cafe_assistant.application.chat import ChatAssistant
from cafe_assistant.domain.models import FinalAnswer, Role, ToolCall
from tests.fakes import FakeGateway, ScriptedLLM


async def test_tool_flow_question_to_answer():
    call = ToolCall("search_knowledge", {"query": "dogs"}, id="c1")
    llm = ScriptedLLM(call, FinalAnswer("Dogs are welcome on the terrace."))
    gateway = FakeGateway(reply="[1] faq.txt: Dogs are welcome on the terrace")

    turn = await ChatAssistant(llm, gateway, "a test assistant").ask("Dogs?")

    assert gateway.invocations == [call]  # the app, not the LLM, ran the tool
    assert turn.answer == "Dogs are welcome on the terrace."
    # second LLM call sees the tool observation, tied to the call id
    second_messages, second_tools = llm.calls[1]
    assert second_messages[-2].role is Role.TOOL and second_messages[-2].tool_call_id == "c1"
    assert second_messages[-1].role is Role.USER  # the 'answer now' nudge
    assert second_tools == []


async def test_answers_directly_without_tool():
    llm = ScriptedLLM(FinalAnswer("Hello!"))
    gateway = FakeGateway()
    turn = await ChatAssistant(llm, gateway, "x").ask("Hi")
    assert turn.tool_call is None and gateway.invocations == []


async def test_grounded_prompt_is_stricter_than_baseline():
    grounded = ScriptedLLM(FinalAnswer("a"))
    baseline = ScriptedLLM(FinalAnswer("a"))
    await ChatAssistant(grounded, FakeGateway(), "x", grounded=True).ask("q")
    await ChatAssistant(baseline, FakeGateway(), "x", grounded=False).ask("q")
    assert "ONLY" in grounded.calls[0][0][0].content
    assert "ONLY" not in baseline.calls[0][0][0].content


async def test_falls_back_when_llm_misbehaves_on_final_step():
    from cafe_assistant.domain.errors import LLMResponseError

    class Flaky(ScriptedLLM):
        def decide(self, messages, tools):
            if self.calls:
                raise LLMResponseError("called a tool when none were offered")
            return super().decide(messages, tools)

    llm = Flaky(ToolCall("search_knowledge", {"query": "x"}, id="c1"))
    turn = await ChatAssistant(llm, FakeGateway(), "x").ask("q")
    assert turn.answer == "Sorry, I could not produce an answer."
    assert turn.tool_call is not None
