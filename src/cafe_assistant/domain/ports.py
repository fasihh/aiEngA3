from collections.abc import Sequence
from typing import Protocol

from cafe_assistant.domain.models import (
    Chunk,
    Decision,
    Document,
    Message,
    SearchHit,
    SearchQuery,
    ToolCall,
    ToolResult,
    ToolSpec,
)


class DocumentSource(Protocol):
    def load(self) -> Sequence[Document]: ...


class Chunker(Protocol):
    def split(self, document: Document) -> Sequence[Chunk]: ...


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class VectorStore(Protocol):
    def upsert(self, chunks: Sequence[Chunk]) -> None: ...
    def search(self, query: SearchQuery) -> Sequence[SearchHit]: ...
    def get_document_chunks(self, document_name: str) -> Sequence[Chunk]: ...
    def list_document_names(self) -> Sequence[str]: ...
    def reset(self) -> None: ...


class LLMClient(Protocol):
    def decide(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Decision: ...


class ToolGateway(Protocol):
    async def list_tools(self) -> Sequence[ToolSpec]: ...
    async def call_tool(self, call: ToolCall) -> ToolResult: ...
