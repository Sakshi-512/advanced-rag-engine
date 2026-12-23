import pytest
from pydantic import ValidationError

from rag_engine.schemas.document import Document


def create_valid_document() -> Document:
    return Document(
        document_id="doc-001",
        content="Loan applicants must satisfy eligibility criteria.",
        source="loan_policy.pdf",
        file_type="pdf",
        page_number=1,
        content_hash="a" * 64,
    )


def test_valid_document_can_be_created() -> None:
    document = create_valid_document()

    assert document.document_id == "doc-001"
    assert document.file_type == "pdf"
    assert document.page_number == 1


def test_empty_content_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Document(
            document_id="doc-001",
            content="",
            source="loan_policy.pdf",
            file_type="pdf",
            page_number=1,
            content_hash="a" * 64,
        )


def test_invalid_file_type_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Document(
            document_id="doc-001",
            content="Some content",
            source="file.docx",
            file_type="docx",
            content_hash="a" * 64,
        )


def test_invalid_page_number_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Document(
            document_id="doc-001",
            content="Some content",
            source="loan_policy.pdf",
            file_type="pdf",
            page_number=0,
            content_hash="a" * 64,
        )


def test_invalid_content_hash_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Document(
            document_id="doc-001",
            content="Some content",
            source="loan_policy.pdf",
            file_type="pdf",
            content_hash="invalid-hash",
        )


def test_document_is_immutable() -> None:
    document = create_valid_document()

    with pytest.raises(ValidationError):
        document.content = "Modified content"  # type: ignore[misc]
