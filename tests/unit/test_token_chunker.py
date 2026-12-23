import hashlib
from unittest.mock import Mock

import pytest

from rag_engine.chunking.token import TokenChunker
from rag_engine.schemas.document import Document


class CharacterTokenizer:
    """Fake tokenizer that treats each character as one token."""

    is_fast = True

    def __call__(
        self,
        text: str,
        **kwargs: object,
    ) -> dict[str, list[tuple[int, int]]]:
        return {"offset_mapping": [(index, index + 1) for index in range(len(text))]}


@pytest.fixture
def sample_document() -> Document:
    content = "abcdefghijklmno"

    return Document(
        document_id="a" * 64,
        content=content,
        source="policy.txt",
        file_type="txt",
        content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )


@pytest.fixture
def mock_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "rag_engine.chunking.token.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: CharacterTokenizer(),
    )


def test_splits_document_by_token_count(
    sample_document: Document,
    mock_tokenizer: None,
) -> None:
    chunks = TokenChunker(
        chunk_size_tokens=5,
        overlap_tokens=1,
    ).chunk(sample_document)

    assert len(chunks) == 4
    assert chunks[0].content == "abcde"
    assert chunks[1].content == "efghi"


def test_adjacent_chunks_overlap(
    sample_document: Document,
    mock_tokenizer: None,
) -> None:
    chunks = TokenChunker(
        chunk_size_tokens=5,
        overlap_tokens=1,
    ).chunk(sample_document)

    assert chunks[0].end_char > chunks[1].start_char


def test_chunk_offsets_match_original_content(
    sample_document: Document,
    mock_tokenizer: None,
) -> None:
    chunks = TokenChunker(
        chunk_size_tokens=5,
        overlap_tokens=1,
    ).chunk(sample_document)

    for chunk in chunks:
        assert sample_document.content[chunk.start_char : chunk.end_char] == chunk.content


def test_chunk_indices_are_sequential(
    sample_document: Document,
    mock_tokenizer: None,
) -> None:
    chunks = TokenChunker().chunk(sample_document)

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_preserves_document_metadata(
    sample_document: Document,
    mock_tokenizer: None,
) -> None:
    chunks = TokenChunker().chunk(sample_document)

    assert chunks[0].document_id == sample_document.document_id
    assert chunks[0].source == sample_document.source
    assert chunks[0].file_type == sample_document.file_type


def test_preserves_pdf_page_number(
    sample_document: Document,
    mock_tokenizer: None,
) -> None:
    document = sample_document.model_copy(update={"file_type": "pdf", "page_number": 3})

    chunks = TokenChunker().chunk(document)

    assert all(chunk.page_number == 3 for chunk in chunks)


def test_chunk_ids_are_deterministic(
    sample_document: Document,
    mock_tokenizer: None,
) -> None:
    chunker = TokenChunker()

    first = chunker.chunk(sample_document)
    second = chunker.chunk(sample_document)

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]


def test_rejects_invalid_chunk_size() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        TokenChunker(chunk_size_tokens=0)


def test_rejects_negative_overlap() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        TokenChunker(overlap_tokens=-1)


def test_rejects_overlap_equal_to_chunk_size() -> None:
    with pytest.raises(ValueError, match="smaller than"):
        TokenChunker(
            chunk_size_tokens=100,
            overlap_tokens=100,
        )


def test_rejects_empty_document(
    sample_document: Document,
    mock_tokenizer: None,
) -> None:
    document = sample_document.model_copy(update={"content": "   \n\t "})

    with pytest.raises(ValueError, match="empty content"):
        TokenChunker().chunk(document)


def test_rejects_non_fast_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = Mock(is_fast=False)

    monkeypatch.setattr(
        "rag_engine.chunking.token.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: tokenizer,
    )

    with pytest.raises(ValueError, match="fast tokenizer"):
        TokenChunker()
