import json
import os
from collections.abc import Sequence
from typing import Any, Self

from openai import APIError, BadRequestError, OpenAI

from cafe_assistant.config import LLM_PROVIDERS, Settings
from cafe_assistant.domain.errors import AssistantError, LLMRequestError, LLMResponseError
from cafe_assistant.domain.models import Decision, FinalAnswer, Message, Role, ToolCall, ToolSpec


class OpenAICompatibleClient:
    def __init__(self, client: OpenAI, model: str, temperature: float = 0.0) -> None:
        self._client = client
        self._model = model
        self._temperature = temperature

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        endpoint = LLM_PROVIDERS.get(settings.llm_provider)
        if endpoint is None:
            raise AssistantError(
                f"Unknown LLM provider {settings.llm_provider!r}; "
                f"choose from {sorted(LLM_PROVIDERS)}"
            )
        api_key = os.environ.get(endpoint.api_key_env)
        if not api_key:
            raise AssistantError(f"Set {endpoint.api_key_env} (see .env.example)")
        client = OpenAI(base_url=endpoint.base_url, api_key=api_key)
        return cls(client, settings.llm_model or endpoint.default_model)

    def decide(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Decision:
        params: dict[str, Any] = {
            "model": self._model,
            "temperature": self._temperature,
            "messages": [_to_wire(m) for m in messages],
        }
        if tools:
            params["tools"] = [_tool_to_wire(t) for t in tools]
            params["parallel_tool_calls"] = False
        try:
            choice = self._client.chat.completions.create(**params).choices[0].message
        except BadRequestError as exc:  # the model produced something the API rejected
            raise LLMResponseError(f"LLM output rejected by the API: {exc.message}") from exc
        except APIError as exc:  # auth, rate limit, network, server error
            raise LLMRequestError(f"LLM request failed: {exc.message}") from exc
        for call in choice.tool_calls or []:
            if call.type == "function":
                return ToolCall(
                    name=call.function.name,
                    arguments=_parse_arguments(call.function.arguments),
                    id=call.id,
                    thought=(choice.content or "").strip(),
                    reasoning=str((choice.model_extra or {}).get("reasoning") or "").strip(),
                )
        if not choice.content:
            raise LLMResponseError("LLM returned neither a tool call nor text")
        return FinalAnswer(choice.content.strip())


def _parse_arguments(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        raise LLMResponseError(f"Tool arguments are not valid JSON: {raw!r}") from exc
    if not isinstance(parsed, dict):
        raise LLMResponseError(f"Tool arguments must be a JSON object, got: {raw!r}")
    return parsed


def _tool_to_wire(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.input_schema,
        },
    }


def _to_wire(message: Message) -> dict[str, Any]:
    if message.role is Role.TOOL:
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    wire: dict[str, Any] = {"role": message.role.value, "content": message.content}
    if message.role is Role.ASSISTANT and message.tool_call:
        wire["content"] = message.content or None
        wire["tool_calls"] = [
            {
                "id": message.tool_call.id,
                "type": "function",
                "function": {
                    "name": message.tool_call.name,
                    "arguments": json.dumps(message.tool_call.arguments),
                },
            }
        ]
    return wire
