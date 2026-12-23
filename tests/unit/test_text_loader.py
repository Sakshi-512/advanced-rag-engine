import hashlib
from pathlib import Path

import pytest

from rag_engine.ingestion.text import TextLoader


def test_loads_text_file(tmp_path: Path) -> None:
    file_path = tmp_path / "policy.txt"
    content = "Loan applicants must satisfy eligibility criteria."
    file_path.write_text(content, encoding="utf-8")

    documents = TextLoader().load(file_path)

    assert len(documents) == 1
    assert documents[0].content == content
    assert documents[0].source == "policy.txt"
    assert documents[0].file_type == "txt"


def test_loads_markdown_file(tmp_path: Path) -> None:
    file_path = tmp_path / "policy.md"
    content = "# Loan Policy\n\nApplicants must meet the criteria."
    file_path.write_text(content, encoding="utf-8")

    documents = TextLoader().load(file_path)

    assert len(documents) == 1
    assert documents[0].content == content
    assert documents[0].file_type == "md"


def test_generates_correct_content_hash(tmp_path: Path) -> None:
    file_path = tmp_path / "policy.txt"
    content = "Sample loan policy."
    file_path.write_text(content, encoding="utf-8")

    documents = TextLoader().load(file_path)

    expected_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

    assert documents[0].content_hash == expected_hash


def test_generates_deterministic_document_id(tmp_path: Path) -> None:
    file_path = tmp_path / "policy.txt"
    file_path.write_text("Sample policy.", encoding="utf-8")

    loader = TextLoader()

    first = loader.load(file_path)
    second = loader.load(file_path)

    assert first[0].document_id == second[0].document_id


def test_rejects_missing_file(tmp_path: Path) -> None:
    file_path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        TextLoader().load(file_path)


def test_rejects_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        TextLoader().load(tmp_path)


def test_rejects_unsupported_file_type(tmp_path: Path) -> None:
    file_path = tmp_path / "policy.docx"
    file_path.write_text("Some content", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file extension"):
        TextLoader().load(file_path)


def test_rejects_empty_file(tmp_path: Path) -> None:
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="no usable text"):
        TextLoader().load(file_path)


def test_rejects_whitespace_only_file(tmp_path: Path) -> None:
    file_path = tmp_path / "empty.txt"
    file_path.write_text("   \n\t  ", encoding="utf-8")

    with pytest.raises(ValueError, match="no usable text"):
        TextLoader().load(file_path)
