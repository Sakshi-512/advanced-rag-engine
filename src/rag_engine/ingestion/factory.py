from pathlib import Path

from rag_engine.ingestion.base import DocumentLoader
from rag_engine.ingestion.pdf import PDFLoader
from rag_engine.ingestion.text import TextLoader


def get_document_loader(file_path: Path) -> DocumentLoader:
    """Return the appropriate loader for a supported file type."""

    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return PDFLoader()

    if suffix in {".txt", ".md"}:
        return TextLoader()

    raise ValueError(f"Unsupported file extension: {suffix}")
