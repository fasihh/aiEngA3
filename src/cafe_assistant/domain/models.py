from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


@dataclass(frozen=True, slots=True)
class Document:
    name: str
    content: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    document_name: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: Chunk
    distance: float


@dataclass(frozen=True, slots=True)
class SearchQuery:
    text: str
    top_k: int = 5
    filters: dict[str, str] = field(default_factory=dict)


# Tools and LLM conversations


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = ""
    thought: str = field(default="", compare=False)  # reason the LLM stated in its reply
    reasoning: str = field(default="", compare=False)  # provider's reasoning


@dataclass(frozen=True, slots=True)
class ToolResult:
    tool_name: str
    content: str
    is_error: bool = False


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str
    tool_call: ToolCall | None = None  # set on ASSISTANT messages that request a tool
    tool_call_id: str | None = None  # set on TOOL messages


@dataclass(frozen=True, slots=True)
class FinalAnswer:
    text: str


Decision = ToolCall | FinalAnswer


@dataclass(frozen=True, slots=True)
class AgentStep:
    index: int
    thought: str
    decision: Decision
    observation: ToolResult | None = None

    def reasoning_excerpt(self, limit: int = 220) -> str:
        text = self.decision.reasoning if isinstance(self.decision, ToolCall) else ""
        return text if len(text) <= limit else text[:limit].rstrip() + "..."
