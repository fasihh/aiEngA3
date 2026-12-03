from collections.abc import Sequence
from pathlib import Path

from cafe_assistant.domain.models import Document


class FileSystemDocumentSource:
    def __init__(self, root: Path, pattern: str = "*.txt") -> None:
        self._root = root
        self._pattern = pattern

    def load(self) -> Sequence[Document]:
        return [
            Document(name=path.name, content=path.read_text(encoding="utf-8"))
            for path in sorted(self._root.glob(self._pattern))
        ]
