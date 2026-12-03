import dataclasses
import os

os.environ.setdefault("TQDM_DISABLE", "1")

from cafe_assistant.config import load_settings
from cafe_assistant.interface.container import build_knowledge

QUESTIONS = [
    "Can I bring my dog to the cafe?",
    "Are you open on Wednesday?",
    "Which cakes are safe for someone who cannot eat dairy?",
    "How do I get there by train?",
    "Is there a place to sit outside?",
]
TOP_K = 3


def main() -> None:
    base = load_settings()
    for strategy in ("whole", "paragraph"):
        settings = dataclasses.replace(base, collection_name=f"compare-{strategy}")
        knowledge = build_knowledge(settings, chunking=strategy)
        report = knowledge.indexer.run()
        print(f"\n{'=' * 78}")
        print(f"STRATEGY: {strategy}  ({report.documents} docs -> {report.chunks} chunks)")
        for question in QUESTIONS:
            print(f"\nQ: {question}")
            for rank, hit in enumerate(knowledge.service.search(question, TOP_K), 1):
                section = hit.chunk.metadata.get("section") or "-"
                print(
                    f"  {rank}. d={hit.distance:.3f}  {hit.chunk.id:<22} [{section}]  "
                    f"({len(hit.chunk.text)} chars)"
                )


if __name__ == "__main__":
    main()
