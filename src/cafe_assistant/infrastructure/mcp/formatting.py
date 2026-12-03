from collections.abc import Sequence

from cafe_assistant.domain.models import SearchHit

NO_RESULTS = "No matching passages were found."


def format_hits(hits: Sequence[SearchHit]) -> str:
    if not hits:
        return NO_RESULTS
    blocks = []
    for rank, hit in enumerate(hits, 1):
        section = hit.chunk.metadata.get("section")
        where = f"{hit.chunk.document_name} > {section}" if section else hit.chunk.document_name
        blocks.append(f"[{rank}] source: {where} (distance: {hit.distance:.2f})\n{hit.chunk.text}")
    return "\n\n".join(blocks)
