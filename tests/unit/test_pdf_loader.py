from pathlib import Path
from unittest.mock import Mock

import pytest

from rag_engine.ingestion.pdf import PDFLoader


def test_loads_pdf_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_path = tmp_path / "policy.pdf"
    file_path.touch()

    pages = [
        Mock(extract_text=Mock(return_value="Page one content.")),
        Mock(extract_text=Mock(return_value="Page two content.")),
    ]

    reader = Mock(pages=pages)
    monkeypatch.setattr("rag_engine.ingestion.pdf.PdfReader", lambda _: reader)

    documents = PDFLoader().load(file_path)

    assert len(documents) == 2
    assert documents[0].content == "Page one content."
    assert documents[1].content == "Page two content."
    assert documents[0].page_number == 1
    assert documents[1].page_number == 2
    assert documents[0].file_type == "pdf"


def test_skips_pages_without_extractable_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_path = tmp_path / "policy.pdf"
    file_path.touch()

    pages = [
        Mock(extract_text=Mock(return_value="Page one content.")),
        Mock(extract_text=Mock(return_value="   ")),
        Mock(extract_text=Mock(return_value=None)),
        Mock(extract_text=Mock(return_value="Page four content.")),
    ]

    reader = Mock(pages=pages)
    monkeypatch.setattr("rag_engine.ingestion.pdf.PdfReader", lambda _: reader)

    documents = PDFLoader().load(file_path)

    assert len(documents) == 2
    assert documents[0].page_number == 1
    assert documents[1].page_number == 4


def test_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        PDFLoader().load(tmp_path / "missing.pdf")


def test_rejects_unsupported_file_type(tmp_path: Path) -> None:
    file_path = tmp_path / "policy.txt"
    file_path.touch()

    with pytest.raises(ValueError, match="Unsupported file extension"):
        PDFLoader().load(file_path)


def test_rejects_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Expected a file"):
        PDFLoader().load(tmp_path)


def test_rejects_pdf_without_extractable_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_path = tmp_path / "scanned.pdf"
    file_path.touch()

    reader = Mock(
        pages=[
            Mock(extract_text=Mock(return_value=None)),
            Mock(extract_text=Mock(return_value="  ")),
        ]
    )

    monkeypatch.setattr("rag_engine.ingestion.pdf.PdfReader", lambda _: reader)

    with pytest.raises(ValueError, match="No extractable text"):
        PDFLoader().load(file_path)
