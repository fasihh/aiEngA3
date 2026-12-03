"""The ReAct agent: an explicit Reason -> Act -> Observe loop, written out by hand.

Each iteration:
  1. REASON  the LLM sees the whole history and the tools, and returns a decision:
             call a tool (with a short stated reason) or give the final answer.
  2. ACT     the APPLICATION (never the LLM) validates and executes the chosen MCP tool.
  3. OBSERVE the result is appended to the history, and the loop goes round again.

Safeguards: a hard step limit, validation of tool names and arguments, tool errors fed back
as observations (so the LLM can correct itself), duplicate-call detection, and truncation of
oversized observations.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from cafe_assistant.application.agent.validation import validate_call
from cafe_assistant.application.prompts import FORCE_FINAL, react_prompt
from cafe_assistant.domain.errors import (
    InvalidToolArgumentsError,
    LLMResponseError,
    ToolExecutionError,
    UnknownToolError,
)
from cafe_assistant.domain.models import (
    AgentStep,
    FinalAnswer,
    Message,
    Role,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from cafe_assistant.domain.ports import LLMClient, ToolGateway

SAFE_STOP_MESSAGE = (
    "I couldn't gather enough reliable information to answer fully within my step limit. "
    "Please ask the café directly, or try rephrasing your question."
)
MAX_OBSERVATION_CHARS = 6000


class StopReason(StrEnum):
    ANSWERED = "answered"
    ANSWERED_AT_LIMIT = "answered_at_limit"  # step budget used up; forced to answer
    MAX_STEPS = "max_steps"  # could not even produce a forced answer


@dataclass(frozen=True, slots=True)
class AgentResult:
    answer: str
    stop_reason: StopReason
    steps: list[AgentStep] = field(default_factory=list)

    @property
    def tool_calls(self) -> int:
        return sum(1 for s in self.steps if s.observation is not None)


class ReActAgent:
    def __init__(
        self,
        llm: LLMClient,
        gateway: ToolGateway,
        description: str,
        *,
        max_steps: int = 6,
        on_step: Callable[[AgentStep], None] | None = None,
    ) -> None:
        self._llm = llm
        self._gateway = gateway
        self._system = react_prompt(description)
        self._max_steps = max_steps
        self._on_step = on_step or (lambda _step: None)

    async def run(self, question: str) -> AgentResult:
        tools = await self._gateway.list_tools()
        messages = [Message(Role.SYSTEM, self._system), Message(Role.USER, question)]
        steps: list[AgentStep] = []
        seen: set[str] = set()

        def record(step: AgentStep) -> None:
            steps.append(step)
            self._on_step(step)

        for index in range(1, self._max_steps + 1):
            last = index == self._max_steps
            if last and steps:  # budget spent: no more tools, answer with what we have
                messages.append(Message(Role.USER, FORCE_FINAL))
            try:
                decision = self._llm.decide(messages, [] if last and steps else tools)  # REASON
            except LLMResponseError as exc:
                if last and steps:
                    break
                # Malformed output (e.g. invalid JSON arguments). Tell the LLM and retry;
                # the attempt still counts against the step limit.
                note = f"Your last reply was invalid ({exc}). Reply again with a valid call."
                messages.append(Message(Role.USER, note))
                record(
                    AgentStep(index, "", ToolCall("<invalid>", {}), ToolResult("<llm>", note, True))
                )
                continue

            if isinstance(decision, FinalAnswer):
                record(AgentStep(index, "", decision))
                reason = (
                    StopReason.ANSWERED_AT_LIMIT if last and len(steps) > 1 else StopReason.ANSWERED
                )
                return AgentResult(decision.text, reason, steps)
            if last and steps:
                break  # asked for a tool although none were offered: give up safely

            observation = await self._act(decision, tools, seen)  # ACT
            record(AgentStep(index, decision.thought, decision, observation))
            messages += [  # OBSERVE
                Message(Role.ASSISTANT, decision.thought, tool_call=decision),
                Message(Role.TOOL, observation.content, tool_call_id=decision.id),
            ]

        return AgentResult(SAFE_STOP_MESSAGE, StopReason.MAX_STEPS, steps)

    async def _act(self, call: ToolCall, tools: Sequence[ToolSpec], seen: set[str]) -> ToolResult:
        """Validate and execute one call. Every failure becomes an error observation."""
        try:
            validate_call(call, tools)
        except (UnknownToolError, InvalidToolArgumentsError) as exc:
            return ToolResult(call.name, f"ERROR: {exc}", is_error=True)

        key = f"{call.name}:{sorted(call.arguments.items())!r}"
        if key in seen:
            return ToolResult(
                call.name,
                "ERROR: you already made this exact call. Use different arguments or "
                "a different tool, or give your final answer.",
                is_error=True,
            )
        seen.add(key)

        try:
            result = await self._gateway.call_tool(call)
        except ToolExecutionError as exc:
            return ToolResult(call.name, f"ERROR: {exc}", is_error=True)
        if len(result.content) > MAX_OBSERVATION_CHARS:
            clipped = result.content[:MAX_OBSERVATION_CHARS] + "\n...[truncated]"
            return ToolResult(result.tool_name, clipped, result.is_error)
        return result
