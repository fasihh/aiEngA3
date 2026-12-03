"""Scripted test doubles for the LLM and the tool gateway (reused by the agent tests)."""

from collections.abc import Sequence

from cafe_assistant.domain.models import Decision, Message, ToolCall, ToolResult, ToolSpec

SEARCH_TOOL = ToolSpec(
    "search_knowledge",
    "Search the knowledge base",
    {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
)


class ScriptedLLM:
    """Returns the scripted decisions in order and records what it was shown."""

    def __init__(self, *decisions: Decision | Exception) -> None:
        self._decisions = list(decisions)
        self.calls: list[tuple[list[Message], list[ToolSpec]]] = []

    def decide(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Decision:
        self.calls.append((list(messages), list(tools)))
        decision = self._decisions.pop(0)
        if isinstance(decision, Exception):
            raise decision
        return decision


class FakeGateway:
    def __init__(
        self,
        tools: Sequence[ToolSpec] = (SEARCH_TOOL,),
        reply: str = "RESULT",
        error: Exception | None = None,
    ) -> None:
        self._tools = list(tools)
        self._reply = reply
        self._error = error
        self.invocations: list[ToolCall] = []

    async def list_tools(self) -> Sequence[ToolSpec]:
        return self._tools

    async def call_tool(self, call: ToolCall) -> ToolResult:
        self.invocations.append(call)
        if self._error:
            raise self._error
        return ToolResult(call.name, self._reply)
