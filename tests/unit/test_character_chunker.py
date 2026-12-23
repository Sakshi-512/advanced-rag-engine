import hashlib

import pytest

from rag_engine.chunking.character import CharacterChunker
from rag_engine.schemas.document import Document


@pytest.fixture
def sample_document() -> Document:
    content = "A" * 2500
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

    return Document(
        document_id="a" * 64,
        content=content,
        source="policy.txt",
        file_type="txt",
        content_hash=content_hash,
    )


def test_short_document_produces_one_chunk(
    sample_document: Document,
) -> None:
    document = sample_document.model_copy(update={"content": "Short document."})

    chunks = CharacterChunker().chunk(document)

    assert len(chunks) == 1
    assert chunks[0].content == "Short document."


def test_long_document_is_split_into_multiple_chunks(
    sample_document: Document,
) -> None:
    chunks = CharacterChunker(
        chunk_size_chars=1000,
        overlap_chars=150,
    ).chunk(sample_document)

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 1000 for chunk in chunks)


def test_adjacent_chunks_overlap(
    sample_document: Document,
) -> None:
    chunks = CharacterChunker(
        chunk_size_chars=1000,
        overlap_chars=150,
    ).chunk(sample_document)

    assert chunks[0].end_char > chunks[1].start_char


def test_chunk_indices_are_sequential(
    sample_document: Document,
) -> None:
    chunks = CharacterChunker().chunk(sample_document)

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_preserves_document_metadata(
    sample_document: Document,
) -> None:
    chunks = CharacterChunker().chunk(sample_document)

    assert chunks[0].document_id == sample_document.document_id
    assert chunks[0].source == sample_document.source
    assert chunks[0].file_type == sample_document.file_type


def test_preserves_pdf_page_number(
    sample_document: Document,
) -> None:
    document = sample_document.model_copy(update={"file_type": "pdf", "page_number": 3})

    chunks = CharacterChunker().chunk(document)

    assert all(chunk.page_number == 3 for chunk in chunks)


def test_chunk_ids_are_deterministic(
    sample_document: Document,
) -> None:
    chunker = CharacterChunker()

    first = chunker.chunk(sample_document)
    second = chunker.chunk(sample_document)

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]


def test_rejects_invalid_chunk_size() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        CharacterChunker(chunk_size_chars=0)


def test_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="smaller than"):
        CharacterChunker(
            chunk_size_chars=100,
            overlap_chars=100,
        )


def test_rejects_negative_overlap() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        CharacterChunker(
            chunk_size_chars=100,
            overlap_chars=-1,
        )


def test_rejects_whitespace_only_document(
    sample_document: Document,
) -> None:
    document = sample_document.model_copy(update={"content": "   \n\t "})

    with pytest.raises(ValueError, match="empty content"):
        CharacterChunker().chunk(document)


def test_chunk_offsets_match_content(
    sample_document: Document,
) -> None:
    chunks = CharacterChunker().chunk(sample_document)

    for chunk in chunks:
        assert sample_document.content[chunk.start_char : chunk.end_char] == chunk.content


def test_prefers_paragraph_boundaries(
    sample_document: Document,
) -> None:
    content = "A" * 850 + "\n\n" + "B" * 850

    document = sample_document.model_copy(update={"content": content})

    chunks = CharacterChunker(
        chunk_size_chars=1000,
        overlap_chars=150,
    ).chunk(document)

    assert len(chunks) == 2
    assert "B" not in chunks[0].content
    assert "A" in chunks[1].content
    assert "B" in chunks[1].content
