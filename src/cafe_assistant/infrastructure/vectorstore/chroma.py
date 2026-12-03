from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chromadb

from cafe_assistant.domain.models import Chunk, SearchHit, SearchQuery
from cafe_assistant.domain.ports import Embedder


class ChromaVectorStore:
    def __init__(self, path: Path | None, collection: str, embedder: Embedder) -> None:
        """``path=None`` gives an in-memory store (used by tests)."""
        self._client = (
            chromadb.PersistentClient(path=str(path)) if path else chromadb.EphemeralClient()
        )
        self._name = collection
        self._embedder = embedder
        self._collection = self._open()

    def _open(self) -> chromadb.Collection:
        return self._client.get_or_create_collection(self._name, metadata={"hnsw:space": "cosine"})

    def upsert(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        self._collection.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=self._embedder.embed_documents([c.text for c in chunks]),  # type: ignore[arg-type]
            metadatas=[{**c.metadata, "document_name": c.document_name} for c in chunks],
        )

    def search(self, query: SearchQuery) -> Sequence[SearchHit]:
        if self._collection.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[self._embedder.embed_query(query.text)],  # type: ignore[arg-type]
            n_results=min(query.top_k, self._collection.count()),
            where=_where(query.filters),
        )
        return [
            SearchHit(_to_chunk(id_, text, meta), distance)
            for id_, text, meta, distance in zip(
                result["ids"][0],
                result["documents"][0],  # type: ignore[index]
                result["metadatas"][0],  # type: ignore[index]
                result["distances"][0],  # type: ignore[index]
                strict=True,
            )
        ]

    def get_document_chunks(self, document_name: str) -> Sequence[Chunk]:
        got = self._collection.get(where={"document_name": document_name})
        chunks = [
            _to_chunk(i, t, m)
            for i, t, m in zip(
                got["ids"], got["documents"] or [], got["metadatas"] or [], strict=True
            )
        ]
        return sorted(chunks, key=lambda c: int(c.id.rsplit("#", 1)[-1]))

    def list_document_names(self) -> Sequence[str]:
        metas = self._collection.get(include=["metadatas"])["metadatas"] or []
        return sorted({str(m["document_name"]) for m in metas})

    def reset(self) -> None:
        self._client.delete_collection(self._name)
        self._collection = self._open()


def _where(filters: dict[str, str]) -> dict[str, Any] | None:
    if not filters:
        return None
    mapped = {("document_name" if k == "source" else k): v for k, v in filters.items()}
    if len(mapped) == 1:
        return mapped
    return {"$and": [{k: v} for k, v in mapped.items()]}


def _to_chunk(id_: str, text: str, meta: Any) -> Chunk:
    meta = dict(meta)
    name = str(meta.pop("document_name"))
    return Chunk(
        id=id_, document_name=name, text=text, metadata={k: str(v) for k, v in meta.items()}
    )
