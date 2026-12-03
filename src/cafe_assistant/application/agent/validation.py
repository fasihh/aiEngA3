"""Checks an LLM-proposed tool call against the tools actually on offer."""

from collections.abc import Sequence

from jsonschema import Draft202012Validator

from cafe_assistant.domain.errors import InvalidToolArgumentsError, UnknownToolError
from cafe_assistant.domain.models import ToolCall, ToolSpec


def validate_call(call: ToolCall, tools: Sequence[ToolSpec]) -> ToolSpec:
    """Return the matching spec, or raise UnknownToolError / InvalidToolArgumentsError."""
    by_name = {t.name: t for t in tools}
    spec = by_name.get(call.name)
    if spec is None:
        raise UnknownToolError(call.name, sorted(by_name))
    errors = sorted(
        Draft202012Validator(spec.input_schema).iter_errors(call.arguments),
        key=lambda e: list(e.path),
    )
    if errors:
        details = "; ".join(
            f"{'.'.join(map(str, e.path)) or 'arguments'}: {e.message}" for e in errors
        )
        raise InvalidToolArgumentsError(f"Invalid arguments for {call.name!r}: {details}")
    return spec
