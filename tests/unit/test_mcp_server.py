import pytest
from mcp.client import Client

from cafe_assistant.application.indexing import IndexKnowledge
from cafe_assistant.application.retrieval import KnowledgeService
from cafe_assistant.domain.models import Document
from cafe_assistant.infrastructure.chunking.strategies import ParagraphChunker
from cafe_assistant.infrastructure.mcp.server import create_server

DOCS = [
    Document("hours.txt", "Hours\n\nOPEN\n\nWe open Monday at eight in the morning.\n"),
    Document("pets.txt", "Pets\n\nANIMALS\n\nDogs are welcome on the terrace outside.\n"),
]


class ListSource:
    def load(self):
        return DOCS


@pytest.fixture
def server(store):
    IndexKnowledge(ListSource(), ParagraphChunker(), store).run()
    return create_server(KnowledgeService(store), "test instructions")


async def test_lists_three_generic_tools(server):
    async with Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"search_knowledge", "list_documents", "get_document"}
    schema = tools["search_knowledge"].input_schema
    assert schema["required"] == ["query"]
    assert not tools["search_knowledge"].description.startswith(" ")


async def test_search_tool_returns_ranked_text(server):
    async with Client(server) as client:
        result = await client.call_tool("search_knowledge", {"query": "dogs terrace", "top_k": 1})
    assert not result.is_error
    assert result.content[0].text.startswith("[1] source: pets.txt > ANIMALS")


async def test_get_document_and_list(server):
    async with Client(server) as client:
        listing = await client.call_tool("list_documents", {})
        doc = await client.call_tool("get_document", {"name": "pets.txt"})
    assert listing.content[0].text == "hours.txt\npets.txt"
    assert "terrace" in doc.content[0].text


async def test_errors_are_reported_not_raised(server):
    async with Client(server) as client:
        missing = await client.call_tool("get_document", {"name": "nope.txt"})
        unknown = await client.call_tool("no_such_tool", {})
        bad_args = await client.call_tool("search_knowledge", {"top_k": 3})
    assert missing.is_error and "No document named" in missing.content[0].text
    assert unknown.is_error
    assert bad_args.is_error
