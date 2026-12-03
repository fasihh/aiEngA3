import hashlib
import re
import uuid
from collections.abc import Sequence

import pytest

from cafe_assistant.infrastructure.vectorstore.chroma import ChromaVectorStore


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder: shared words => closer vectors."""

    DIM = 2048

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.DIM
        for word in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


@pytest.fixture
def store() -> ChromaVectorStore:
    return ChromaVectorStore(None, f"test-{uuid.uuid4().hex}", FakeEmbedder())
