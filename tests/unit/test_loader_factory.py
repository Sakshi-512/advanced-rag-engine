from pathlib import Path

import pytest

from rag_engine.ingestion.base import DocumentLoader
from rag_engine.ingestion.factory import get_document_loader
from rag_engine.ingestion.pdf import PDFLoader
from rag_engine.ingestion.text import TextLoader


def test_returns_pdf_loader() -> None:
    loader = get_document_loader(Path("policy.pdf"))

    assert isinstance(loader, PDFLoader)
    assert isinstance(loader, DocumentLoader)


def test_returns_text_loader_for_txt() -> None:
    loader = get_document_loader(Path("policy.txt"))

    assert isinstance(loader, TextLoader)


def test_returns_text_loader_for_markdown() -> None:
    loader = get_document_loader(Path("policy.md"))

    assert isinstance(loader, TextLoader)


def test_supports_uppercase_extensions() -> None:
    loader = get_document_loader(Path("policy.PDF"))

    assert isinstance(loader, PDFLoader)


def test_rejects_unsupported_extension() -> None:
    with pytest.raises(ValueError, match="Unsupported file extension"):
        get_document_loader(Path("policy.docx"))
