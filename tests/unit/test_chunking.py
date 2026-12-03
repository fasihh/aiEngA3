import pytest

from cafe_assistant.domain.models import Document
from cafe_assistant.infrastructure.chunking.strategies import (
    ParagraphChunker,
    WholeDocumentChunker,
    build_chunker,
)

DOC = Document(
    "a.txt",
    "Cafe - Hours\n\nWHEN WE OPEN\n\nMonday: 8 to 6.\n\nWednesday: closed.\n\n"
    "PARKING\n\nNo car park.\n",
)


def test_whole_is_single_chunk():
    chunks = WholeDocumentChunker().split(DOC)
    assert len(chunks) == 1 and "PARKING" in chunks[0].text


def test_paragraph_splits_by_section_and_carries_context():
    chunks = ParagraphChunker(max_chars=500).split(DOC)
    assert [c.metadata["section"] for c in chunks] == ["WHEN WE OPEN", "PARKING"]
    assert all(c.text.startswith("Cafe - Hours") for c in chunks)
    assert [c.id for c in chunks] == ["a.txt#0", "a.txt#1"]


def test_paragraph_respects_max_chars():
    chunks = ParagraphChunker(max_chars=20).split(DOC)
    assert len(chunks) == 3  # the two WHEN WE OPEN paragraphs no longer fit together


def test_unknown_strategy():
    with pytest.raises(ValueError):
        build_chunker("nope")
