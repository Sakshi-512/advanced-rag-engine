from abc import ABC, abstractmethod
from pathlib import Path

from rag_engine.schemas.document import Document


class DocumentLoader(ABC):
    """Common interface for supported document loaders."""

    @abstractmethod
    def load(self, file_path: Path) -> list[Document]:
        """Extract documents from the given file."""
        raise NotImplementedError
