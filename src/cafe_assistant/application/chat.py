"""Part C: one-shot tool-using RAG.

question -> LLM decides on a tool -> app invokes it over MCP -> LLM answers from the result.
There is no loop here: the LLM gets exactly one chance to call a tool. The iterative version
is the ReAct agent.
"""

from dataclasses import dataclass

from cafe_assistant.application.prompts import system_prompt
from cafe_assistant.domain.errors import LLMResponseError
from cafe_assistant.domain.models import FinalAnswer, Message, Role, ToolCall, ToolResult
from cafe_assistant.domain.ports import LLMClient, ToolGateway

ANSWER_NOW = "Using the tool results above, answer the question now. Do not call any more tools."
UNABLE_TO_ANSWER = "Sorry, I could not produce an answer."


@dataclass(frozen=True, slots=True)
class ChatTurn:
    """What happened for one question, for display and tests."""

    question: str
    answer: str
    tool_call: ToolCall | None = None
    tool_result: ToolResult | None = None


class ChatAssistant:
    def __init__(
        self, llm: LLMClient, gateway: ToolGateway, description: str, *, grounded: bool = True
    ) -> None:
        self._llm = llm
        self._gateway = gateway
        self._system = system_prompt(description, grounded=grounded)

    async def ask(self, question: str) -> ChatTurn:
        tools = await self._gateway.list_tools()
        messages = [Message(Role.SYSTEM, self._system), Message(Role.USER, question)]

        first = self._llm.decide(messages, tools)  # LLM chooses answer or calls a tool
        if isinstance(first, FinalAnswer):
            return ChatTurn(question, first.text)

        result = await self._gateway.call_tool(first)  # the app invokes the tool via MCP
        messages += [
            Message(Role.ASSISTANT, "", tool_call=first),
            Message(Role.TOOL, result.content, tool_call_id=first.id),
        ]
        messages.append(Message(Role.USER, ANSWER_NOW))
        try:
            final = self._llm.decide(messages, [])  # LLM answers from the retrieved context
        except LLMResponseError:
            final = None
        if not isinstance(final, FinalAnswer):
            return ChatTurn(question, UNABLE_TO_ANSWER, first, result)
        return ChatTurn(question, final.text, first, result)
