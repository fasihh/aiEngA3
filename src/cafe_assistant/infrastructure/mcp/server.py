from collections.abc import Callable
from functools import wraps
from inspect import cleandoc
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from cafe_assistant.application.retrieval import KnowledgeService
from cafe_assistant.domain.errors import AssistantError
from cafe_assistant.infrastructure.mcp.formatting import format_hits

MAX_TOP_K = 20


def _tool(server: MCPServer) -> Callable[[Callable[..., str]], Callable[..., str]]:
    def register(fn: Callable[..., str]) -> Callable[..., str]:
        @wraps(fn)
        def guarded(*args: Any, **kwargs: Any) -> str:
            try:
                return fn(*args, **kwargs)
            except AssistantError as exc:
                raise ToolError(str(exc)) from exc

        guarded.__doc__ = cleandoc(fn.__doc__ or "")
        registered: Any = server.tool()(guarded)
        return registered  # type: ignore[no-any-return]

    return register


def create_server(service: KnowledgeService, instructions: str) -> MCPServer:
    server = MCPServer("knowledge-server", instructions=instructions, log_level="WARNING")

    @_tool(server)
    def search_knowledge(query: str, top_k: int = 5, source: str | None = None) -> str:
        """Search the knowledge base by meaning and return the most relevant passages.

        Use this to find facts. Phrase the query as the topic or question being looked
        up. If the first results do not contain the answer, try again with different
        wording. An answer that is not in the results should be treated as unknown.

        Args:
            query: What to look for, e.g. "opening hours" or "can I bring a dog".
            top_k: How many passages to return (1-20, default 5).
            source: Optional document name (see list_documents) to restrict the search to.

        Returns:
            Passages ranked best first, each with its source document and a distance
            score (lower means a closer match).
        """
        hits = service.search(query, top_k=min(max(top_k, 1), MAX_TOP_K), source=source)
        return format_hits(hits)

    @_tool(server)
    def list_documents() -> str:
        """List the names of all documents in the knowledge base, one per line.

        Use this to see what information exists or to find a name for get_document.
        """
        return "\n".join(service.list_documents())

    @_tool(server)
    def get_document(name: str) -> str:
        """Return the full text of one document by its exact name.

        Use this when a document is already identified, for example via list_documents
        or a search result. To find information by meaning, use search_knowledge.

        Args:
            name: Exact document name, e.g. "faq.txt".
        """
        return service.get_document(name)

    return server
