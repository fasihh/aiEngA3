"""Use cases for reading the knowledge base. The MCP tools are thin wrappers over this."""

from collections.abc import Sequence

from cafe_assistant.domain.errors import DocumentNotFoundError
from cafe_assistant.domain.models import SearchHit, SearchQuery
from cafe_assistant.domain.ports import VectorStore


class KnowledgeService:
    def __init__(self, store: VectorStore, default_top_k: int = 5) -> None:
        self._store = store
        self._default_top_k = default_top_k

    def search(
        self, query: str, top_k: int | None = None, source: str | None = None
    ) -> Sequence[SearchHit]:
        k = top_k if top_k is not None else self._default_top_k
        return self._store.search(
            SearchQuery(text=query, top_k=max(1, k), filters={"source": source} if source else {})
        )

    def list_documents(self) -> Sequence[str]:
        return self._store.list_document_names()

    def get_document(self, name: str) -> str:
        chunks = self._store.get_document_chunks(name)
        if not chunks:
            raise DocumentNotFoundError(
                f"No document named {name!r}. Available: {', '.join(self.list_documents())}"
            )
        return "\n\n".join(c.text for c in chunks)
