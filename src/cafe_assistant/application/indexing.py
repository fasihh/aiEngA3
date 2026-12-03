"""Use case: load documents, chunk them, and store them for retrieval."""

from dataclasses import dataclass

from cafe_assistant.domain.ports import Chunker, DocumentSource, VectorStore


@dataclass(frozen=True, slots=True)
class IndexingReport:
    documents: int
    chunks: int


class IndexKnowledge:
    def __init__(self, source: DocumentSource, chunker: Chunker, store: VectorStore) -> None:
        self._source = source
        self._chunker = chunker
        self._store = store

    def run(self, *, rebuild: bool = True) -> IndexingReport:
        documents = self._source.load()
        if rebuild:
            self._store.reset()
        chunks = [chunk for doc in documents for chunk in self._chunker.split(doc)]
        self._store.upsert(chunks)
        return IndexingReport(documents=len(documents), chunks=len(chunks))
