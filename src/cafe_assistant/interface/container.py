from dataclasses import dataclass

from cafe_assistant.application.indexing import IndexKnowledge
from cafe_assistant.application.retrieval import KnowledgeService
from cafe_assistant.config import Settings
from cafe_assistant.infrastructure.chunking.strategies import build_chunker
from cafe_assistant.infrastructure.documents.filesystem import FileSystemDocumentSource
from cafe_assistant.infrastructure.embeddings.sentence_transformer import (
    SentenceTransformerEmbedder,
)
from cafe_assistant.infrastructure.vectorstore.chroma import ChromaVectorStore


@dataclass(frozen=True, slots=True)
class KnowledgeContainer:
    indexer: IndexKnowledge
    service: KnowledgeService


def build_knowledge(settings: Settings, *, chunking: str | None = None) -> KnowledgeContainer:
    store = ChromaVectorStore(
        settings.chroma_path,
        settings.collection_name,
        SentenceTransformerEmbedder(settings.embedding_model),
    )
    indexer = IndexKnowledge(
        FileSystemDocumentSource(settings.documents_path),
        build_chunker(chunking or settings.chunking),
        store,
    )
    return KnowledgeContainer(indexer, KnowledgeService(store, settings.default_top_k))
