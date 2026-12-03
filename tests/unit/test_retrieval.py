import pytest

from cafe_assistant.application.indexing import IndexKnowledge
from cafe_assistant.application.retrieval import KnowledgeService
from cafe_assistant.domain.errors import DocumentNotFoundError
from cafe_assistant.domain.models import Document
from cafe_assistant.infrastructure.chunking.strategies import ParagraphChunker

DOCS = [
    Document("hours.txt", "Hours\n\nOPEN\n\nWe open Monday at eight in the morning.\n"),
    Document("pets.txt", "Pets\n\nANIMALS\n\nDogs are welcome on the terrace outside.\n"),
]


class ListSource:
    def load(self):
        return DOCS


@pytest.fixture
def service(store) -> KnowledgeService:
    report = IndexKnowledge(ListSource(), ParagraphChunker(), store).run()
    assert (report.documents, report.chunks) == (2, 2)
    return KnowledgeService(store, default_top_k=2)


def test_search_ranks_relevant_first(service):
    hits = service.search("dogs terrace")
    assert hits[0].chunk.document_name == "pets.txt"
    assert hits[0].distance <= hits[1].distance


def test_top_k_and_source_filter(service):
    assert len(service.search("anything", top_k=1)) == 1
    hits = service.search("dogs", source="hours.txt")
    assert {h.chunk.document_name for h in hits} == {"hours.txt"}


def test_list_and_get_document(service):
    assert service.list_documents() == ["hours.txt", "pets.txt"]
    assert "terrace" in service.get_document("pets.txt")
    with pytest.raises(DocumentNotFoundError):
        service.get_document("missing.txt")


def test_reindex_is_idempotent(store):
    idx = IndexKnowledge(ListSource(), ParagraphChunker(), store)
    idx.run()
    idx.run()
    assert len(store.list_document_names()) == 2
