import re
from collections.abc import Callable, Sequence

from cafe_assistant.domain.models import Chunk, Document
from cafe_assistant.domain.ports import Chunker

_HEADING = re.compile(r"^[A-Z0-9][A-Z0-9 ,'&/()-]{2,}$")


class WholeDocumentChunker:
    def split(self, document: Document) -> Sequence[Chunk]:
        return [
            Chunk(
                id=f"{document.name}#0",
                document_name=document.name,
                text=document.content.strip(),
                metadata={**document.metadata, "section": "", "strategy": "whole"},
            )
        ]


class ParagraphChunker:
    """Splits on blank lines, tracks the ALL-CAPS section heading, packs paragraphs
    up to ``max_chars``, and prefixes each chunk with the document title and heading
    so a chunk is understandable on its own."""

    def __init__(self, max_chars: int = 500) -> None:
        self._max_chars = max_chars

    def split(self, document: Document) -> Sequence[Chunk]:
        blocks = [b.strip() for b in re.split(r"\n\s*\n", document.content) if b.strip()]
        title = blocks[0] if blocks else document.name
        section = ""
        buffer: list[str] = []
        groups: list[tuple[str, str]] = []

        def flush() -> None:
            if buffer:
                groups.append((section, "\n\n".join(buffer)))
                buffer.clear()

        for block in blocks[1:]:
            if _HEADING.match(block):
                flush()
                section = block
                continue
            if buffer and len("\n\n".join([*buffer, block])) > self._max_chars:
                flush()
            buffer.append(block)
        flush()

        return [
            Chunk(
                id=f"{document.name}#{i}",
                document_name=document.name,
                text="\n".join(p for p in (title, sec, body) if p),
                metadata={**document.metadata, "section": sec, "strategy": "paragraph"},
            )
            for i, (sec, body) in enumerate(groups)
        ]


def build_chunker(name: str) -> Chunker:
    chunkers: dict[str, Callable[[], Chunker]] = {
        "whole": WholeDocumentChunker,
        "paragraph": ParagraphChunker,
    }
    if name not in chunkers:
        raise ValueError(f"Unknown chunking strategy {name!r}; choose from {sorted(chunkers)}")
    return chunkers[name]()
