import hashlib

import pytest

from rag_engine.ingestion.normalizer import DocumentNormalizer
from rag_engine.schemas.document import Document


@pytest.fixture
def sample_document() -> Document:
    content = "Loan Policy"
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

    return Document(
        document_id="a" * 64,
        content=content,
        source="policy.txt",
        file_type="txt",
        content_hash=content_hash,
    )


def test_removes_null_characters(
    sample_document: Document,
) -> None:
    document = sample_document.model_copy(update={"content": "Loan\x00 Policy"})

    result = DocumentNormalizer().normalize(document)

    assert result.content == "Loan Policy"


def test_normalizes_line_endings(
    sample_document: Document,
) -> None:
    document = sample_document.model_copy(update={"content": "Line one\r\nLine two\rLine three"})

    result = DocumentNormalizer().normalize(document)

    assert result.content == "Line one\nLine two\nLine three"


def test_removes_trailing_line_whitespace(
    sample_document: Document,
) -> None:
    document = sample_document.model_copy(update={"content": "Line one   \nLine two\t"})

    result = DocumentNormalizer().normalize(document)

    assert result.content == "Line one\nLine two"


def test_collapses_excessive_blank_lines(
    sample_document: Document,
) -> None:
    document = sample_document.model_copy(update={"content": "Paragraph one\n\n\n\nParagraph two"})

    result = DocumentNormalizer().normalize(document)

    assert result.content == "Paragraph one\n\nParagraph two"


def test_preserves_paragraph_breaks(
    sample_document: Document,
) -> None:
    document = sample_document.model_copy(update={"content": "Paragraph one\n\nParagraph two"})

    result = DocumentNormalizer().normalize(document)

    assert result.content == "Paragraph one\n\nParagraph two"


def test_recalculates_content_hash(
    sample_document: Document,
) -> None:
    document = sample_document.model_copy(update={"content": "  Loan Policy  "})

    result = DocumentNormalizer().normalize(document)

    expected_hash = hashlib.sha256(b"Loan Policy").hexdigest()

    assert result.content_hash == expected_hash


def test_preserves_pdf_page_number(
    sample_document: Document,
) -> None:
    document = sample_document.model_copy(update={"file_type": "pdf", "page_number": 3})

    result = DocumentNormalizer().normalize(document)

    assert result.page_number == 3
    assert result.file_type == "pdf"


def test_rejects_empty_content_after_normalization(
    sample_document: Document,
) -> None:
    document = sample_document.model_copy(update={"content": "\x00 \n\t "})

    with pytest.raises(ValueError, match="no usable text"):
        DocumentNormalizer().normalize(document)


def test_does_not_modify_original_document(
    sample_document: Document,
) -> None:
    DocumentNormalizer().normalize(sample_document)

    assert sample_document.content == "Loan Policy"
