"""End to end over real stdio: client process -> server process -> ChromaDB.

Needs the index to exist (run `cafe-index` first) and loads the embedding model.
"""

import pytest

from cafe_assistant.config import load_settings
from cafe_assistant.domain.models import ToolCall
from cafe_assistant.infrastructure.mcp.gateway import McpToolGateway

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _require_index():
    if not (load_settings().chroma_path / "chroma.sqlite3").exists():
        pytest.skip("run `uv run python -m cafe_assistant.interface.cli index` first")


async def test_discovery_and_call_over_stdio():
    async with McpToolGateway() as gateway:
        names = {t.name for t in await gateway.list_tools()}
        assert {"search_knowledge", "list_documents", "get_document"} <= names

        result = await gateway.call_tool(
            ToolCall("search_knowledge", {"query": "can I bring a dog", "top_k": 1})
        )
        assert not result.is_error and "faq.txt" in result.content

        missing = await gateway.call_tool(ToolCall("get_document", {"name": "nope.txt"}))
        assert missing.is_error and "No document named" in missing.content
