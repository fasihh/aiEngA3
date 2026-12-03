"""Part B (steps 8-10): the same exchanges as 02_mcp_raw.py, through the official SDK.

    uv run python walkthrough/03_mcp_sdk.py

Roles: the *server* is cafe_assistant.interface.mcp_server (tools: search_knowledge,
list_documents, get_document). The *client* is McpToolGateway, which wraps the SDK's
ClientSession. The SDK does the process spawning, JSON, ids and the initialized notification.
"""

import asyncio

from cafe_assistant.domain.models import ToolCall
from cafe_assistant.infrastructure.mcp.gateway import McpToolGateway


async def main() -> None:
    async with McpToolGateway() as gateway:
        print("[1] tools/list")
        for tool in await gateway.list_tools():
            props = list(tool.input_schema.get("properties", {}))
            print(f"\t{tool.name}({', '.join(props)})")

        print("\n[2] tools/call search_knowledge")
        call = ToolCall("search_knowledge", {"query": "can I bring a dog", "top_k": 2})
        result = await gateway.call_tool(call)
        print(f"\tis_error={result.is_error}\n")
        print(f"\t{result.content.replace('\n', '\n    ')}")

        response = await gateway.call_tool(ToolCall("list_documents", {}))
        print("\n[3] tools/call list_documents")
        print(f"\t{response.content.replace('\n', ', ')}")


if __name__ == "__main__":
    asyncio.run(main())
