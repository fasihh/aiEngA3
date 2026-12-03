import os
import sys
from collections.abc import Sequence
from contextlib import AsyncExitStack
from types import TracebackType
from typing import Self

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import MCPError
from mcp.types import TextContent

from cafe_assistant.domain.errors import AssistantError, ToolExecutionError
from cafe_assistant.domain.models import ToolCall, ToolResult, ToolSpec


def default_server_params() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "cafe_assistant.interface.mcp_server"],
        env=dict(os.environ),
    )


class McpToolGateway:
    def __init__(self, params: StdioServerParameters | None = None) -> None:
        self._params = params or default_server_params()
        self._stack = AsyncExitStack()
        self._session: ClientSession | None = None

    async def __aenter__(self) -> Self:
        read, write = await self._stack.enter_async_context(
            stdio_client(self._params, errlog=sys.stderr)
        )
        session = await self._stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        self._session = session
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        await self._stack.aclose()
        self._session = None

    def _require_session(self) -> ClientSession:
        if self._session is None:
            raise AssistantError("McpToolGateway used outside of 'async with'")
        return self._session

    async def list_tools(self) -> Sequence[ToolSpec]:
        listing = await self._require_session().list_tools()
        return [ToolSpec(t.name, t.description or "", dict(t.input_schema)) for t in listing.tools]

    async def call_tool(self, call: ToolCall) -> ToolResult:
        try:
            result = await self._require_session().call_tool(call.name, call.arguments)
        except (MCPError, TimeoutError) as exc:
            raise ToolExecutionError(f"MCP call to {call.name!r} failed: {exc}") from exc
        text = "\n".join(c.text for c in result.content if isinstance(c, TextContent))
        return ToolResult(call.name, text, is_error=result.is_error)
