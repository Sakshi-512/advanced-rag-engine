from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest

from rag_engine.core.config import Settings
from rag_engine.embeddings.service import EmbeddingService
from rag_engine.schemas.chunk import Chunk
from rag_engine.vectorstore.store import VectorStore


@pytest.fixture
def mock_embedding_service() -> MagicMock:
    service = MagicMock(spec=EmbeddingService)
    service.embed_texts.return_value = [
        [0.6, 0.8],
        [0.8, 0.6],
    ]
    return service


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    document_id = "a" * 64

    return [
        Chunk(
            chunk_id="b" * 64,
            document_id=document_id,
            content="A borrower must repay the loan.",
            source="loan_policy.pdf",
            file_type="pdf",
            page_number=1,
            chunk_index=0,
            start_char=0,
            end_char=32,
            content_hash="c" * 64,
        ),
        Chunk(
            chunk_id="d" * 64,
            document_id=document_id,
            content="Income verification is required.",
            source="loan_policy.pdf",
            file_type="pdf",
            page_number=2,
            chunk_index=1,
            start_char=0,
            end_char=33,
            content_hash="e" * 64,
        ),
    ]


@pytest.fixture
def vector_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mock_embedding_service: MagicMock,
) -> VectorStore:
    settings = Settings(
        _env_file=None,
        chroma_persist_directory=tmp_path,
        chroma_collection_name="test_chunks",
    )

    monkeypatch.setattr(
        "rag_engine.vectorstore.store.get_settings",
        lambda: settings,
    )

    return VectorStore(embedding_service=cast(EmbeddingService, mock_embedding_service))


def test_vector_store_creates_persistent_directory(
    vector_store: VectorStore,
) -> None:
    assert vector_store.persist_directory.exists()
    assert vector_store.persist_directory.is_dir()


def test_vector_store_creates_collection(
    vector_store: VectorStore,
) -> None:
    assert vector_store.collection.name == "test_chunks"


def test_vector_store_uses_cosine_distance(
    vector_store: VectorStore,
) -> None:
    assert vector_store.collection.metadata == {"hnsw:space": "cosine"}


def test_vector_store_preserves_data_between_instances(
    vector_store: VectorStore,
    mock_embedding_service: MagicMock,
) -> None:
    vector_store.collection.add(
        ids=["test-chunk-1"],
        embeddings=[[0.6, 0.8]],
        documents=["A borrower must repay the loan."],
        metadatas=[{"source": "loan_policy.pdf"}],
    )

    reopened_store = VectorStore(embedding_service=cast(EmbeddingService, mock_embedding_service))

    result = reopened_store.collection.get(
        ids=["test-chunk-1"],
        include=["documents", "metadatas"],
    )

    assert result["ids"] == ["test-chunk-1"]
    assert result["documents"] == ["A borrower must repay the loan."]
    assert result["metadatas"] == [{"source": "loan_policy.pdf"}]


def test_add_chunks_stores_documents_and_embeddings(
    vector_store: VectorStore,
    mock_embedding_service: MagicMock,
    sample_chunks: list[Chunk],
) -> None:
    vector_store.add_chunks(sample_chunks)

    mock_embedding_service.embed_texts.assert_called_once_with(
        [chunk.content for chunk in sample_chunks]
    )

    result = vector_store.collection.get(
        include=["documents", "metadatas", "embeddings"],
    )

    assert len(result["ids"]) == 2
    assert result["documents"] == [chunk.content for chunk in sample_chunks]
    assert result["embeddings"] is not None
    assert result["embeddings"].shape == (2, 2)


def test_add_chunks_stores_chunk_metadata(
    vector_store: VectorStore,
    sample_chunks: list[Chunk],
) -> None:
    vector_store.add_chunks(sample_chunks)

    result = vector_store.collection.get(
        ids=[sample_chunks[0].chunk_id],
        include=["metadatas"],
    )

    assert result["metadatas"] == [
        {
            "document_id": sample_chunks[0].document_id,
            "source": "loan_policy.pdf",
            "file_type": "pdf",
            "page_number": 1,
            "chunk_index": 0,
            "start_char": 0,
            "end_char": 32,
            "content_hash": sample_chunks[0].content_hash,
        }
    ]


def test_add_chunks_does_not_create_duplicate_ids(
    vector_store: VectorStore,
    sample_chunks: list[Chunk],
) -> None:
    vector_store.add_chunks(sample_chunks)
    vector_store.add_chunks(sample_chunks)

    assert vector_store.collection.count() == 2


def test_add_chunks_rejects_empty_list(
    vector_store: VectorStore,
    mock_embedding_service: MagicMock,
) -> None:
    with pytest.raises(ValueError, match="chunks cannot be empty"):
        vector_store.add_chunks([])

    mock_embedding_service.embed_texts.assert_not_called()


@pytest.fixture
def populated_vector_store(
    vector_store: VectorStore,
    mock_embedding_service: MagicMock,
    sample_chunks: list[Chunk],
) -> VectorStore:
    mock_embedding_service.embed_query.return_value = [0.6, 0.8]
    vector_store.add_chunks(sample_chunks)
    return vector_store


def test_search_returns_chunks_in_similarity_order(
    populated_vector_store: VectorStore,
) -> None:
    results = populated_vector_store.search("loan repayment")

    assert len(results) == 2
    assert results[0].chunk.chunk_id == "b" * 64
    assert results[1].chunk.chunk_id == "d" * 64
    assert results[0].distance < results[1].distance
    assert results[0].distance == pytest.approx(0.0, abs=1e-6)


def test_search_respects_top_k(
    populated_vector_store: VectorStore,
) -> None:
    results = populated_vector_store.search("loan repayment", top_k=1)

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "b" * 64


def test_search_uses_configured_default_top_k(
    populated_vector_store: VectorStore,
) -> None:
    populated_vector_store.retrieval_top_k = 1

    results = populated_vector_store.search("loan repayment")

    assert len(results) == 1


def test_search_filters_by_metadata(
    populated_vector_store: VectorStore,
) -> None:
    results = populated_vector_store.search(
        "loan repayment",
        where={"page_number": 2},
    )

    assert len(results) == 1
    assert results[0].chunk.page_number == 2


def test_search_returns_empty_list_for_empty_collection(
    vector_store: VectorStore,
    mock_embedding_service: MagicMock,
) -> None:
    results = vector_store.search("loan repayment")

    assert results == []
    mock_embedding_service.embed_query.assert_not_called()


def test_search_reconstructs_chunk_metadata(
    populated_vector_store: VectorStore,
    sample_chunks: list[Chunk],
) -> None:
    results = populated_vector_store.search("loan repayment")

    assert results[0].chunk == sample_chunks[0]


def test_search_rejects_empty_query(
    vector_store: VectorStore,
    mock_embedding_service: MagicMock,
) -> None:
    with pytest.raises(ValueError, match="query cannot be empty"):
        vector_store.search("")

    mock_embedding_service.embed_query.assert_not_called()


def test_search_rejects_whitespace_query(
    vector_store: VectorStore,
) -> None:
    with pytest.raises(ValueError, match="query cannot be empty"):
        vector_store.search("   ")


@pytest.mark.parametrize("top_k", [0, 101])
def test_search_rejects_invalid_top_k(
    vector_store: VectorStore,
    top_k: int,
) -> None:
    with pytest.raises(ValueError, match="top_k must be between 1 and 100"):
        vector_store.search("loan repayment", top_k=top_k)


def test_get_all_chunks_returns_empty_list(
    vector_store: VectorStore,
) -> None:
    assert vector_store.get_all_chunks() == []


def test_get_all_chunks_reconstructs_original_chunks(
    populated_vector_store: VectorStore,
    sample_chunks: list[Chunk],
) -> None:
    results = populated_vector_store.get_all_chunks()

    chunks_by_id = {chunk.chunk_id: chunk for chunk in results}
    expected_by_id = {chunk.chunk_id: chunk for chunk in sample_chunks}

    assert chunks_by_id == expected_by_id


def test_get_all_chunks_supports_pagination(
    populated_vector_store: VectorStore,
    sample_chunks: list[Chunk],
) -> None:
    results = populated_vector_store.get_all_chunks(batch_size=1)

    chunks_by_id = {chunk.chunk_id: chunk for chunk in results}
    expected_by_id = {chunk.chunk_id: chunk for chunk in sample_chunks}

    assert len(results) == len(sample_chunks)
    assert chunks_by_id == expected_by_id


@pytest.mark.parametrize("batch_size", [0, -1, 10001])
def test_get_all_chunks_rejects_invalid_batch_size(
    vector_store: VectorStore,
    batch_size: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="batch_size must be between 1 and 10000",
    ):
        vector_store.get_all_chunks(batch_size=batch_size)


def test_get_source_hash_returns_none_for_unknown_source(
    vector_store: VectorStore,
) -> None:
    assert vector_store.get_source_hash("missing.md") is None


def test_get_source_hash_returns_none_for_legacy_chunks(
    vector_store: VectorStore,
    sample_chunks: list[Chunk],
) -> None:
    vector_store.add_chunks(sample_chunks)

    assert vector_store.get_source_hash("loan_policy.pdf") is None


def test_replace_source_chunks_stores_source_hash(
    vector_store: VectorStore,
    sample_chunks: list[Chunk],
) -> None:
    source_hash = "f" * 64

    vector_store.replace_source_chunks(
        source="loan_policy.pdf",
        chunks=sample_chunks,
        source_hash=source_hash,
    )

    assert vector_store.get_source_hash("loan_policy.pdf") == source_hash


def test_get_all_sources_returns_distinct_source_paths(
    vector_store: VectorStore,
    sample_chunks: list[Chunk],
) -> None:
    vector_store.add_chunks(sample_chunks)

    assert vector_store.get_all_sources() == {"loan_policy.pdf"}


def test_get_all_sources_supports_pagination(
    vector_store: VectorStore,
    sample_chunks: list[Chunk],
) -> None:
    vector_store.add_chunks(sample_chunks)

    assert vector_store.get_all_sources(batch_size=1) == {"loan_policy.pdf"}


@pytest.mark.parametrize("batch_size", [0, -1, 10001])
def test_get_all_sources_rejects_invalid_batch_size(
    vector_store: VectorStore,
    batch_size: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="batch_size must be between 1 and 10000",
    ):
        vector_store.get_all_sources(batch_size=batch_size)


def test_replace_source_chunks_removes_stale_chunks(
    vector_store: VectorStore,
    mock_embedding_service: MagicMock,
    sample_chunks: list[Chunk],
) -> None:
    vector_store.add_chunks(sample_chunks)

    replacement = sample_chunks[0].model_copy(
        update={
            "chunk_id": "f" * 64,
            "content": "The updated loan policy.",
            "content_hash": "e" * 64,
        }
    )

    mock_embedding_service.embed_texts.return_value = [[0.6, 0.8]]

    vector_store.replace_source_chunks(
        source="loan_policy.pdf",
        chunks=[replacement],
        source_hash="a" * 64,
    )

    results = vector_store.collection.get(
        where={"source": "loan_policy.pdf"},
        include=["documents", "metadatas"],
    )

    assert results["ids"] == ["f" * 64]
    assert results["documents"] == ["The updated loan policy."]
    assert results["metadatas"] == [
        {
            "document_id": replacement.document_id,
            "source": "loan_policy.pdf",
            "file_type": "pdf",
            "page_number": 1,
            "chunk_index": 0,
            "start_char": 0,
            "end_char": 32,
            "content_hash": "e" * 64,
            "source_hash": "a" * 64,
        }
    ]


def test_replace_source_chunks_rejects_chunks_from_another_source(
    vector_store: VectorStore,
    sample_chunks: list[Chunk],
) -> None:
    with pytest.raises(ValueError, match="all chunks must belong"):
        vector_store.replace_source_chunks(
            source="another_file.pdf",
            chunks=sample_chunks,
            source_hash="a" * 64,
        )


@pytest.mark.parametrize(
    "source_hash",
    ["", "a" * 63, "g" * 64, "A" * 64],
)
def test_replace_source_chunks_rejects_invalid_hash(
    vector_store: VectorStore,
    sample_chunks: list[Chunk],
    source_hash: str,
) -> None:
    with pytest.raises(ValueError, match="SHA-256"):
        vector_store.replace_source_chunks(
            source="loan_policy.pdf",
            chunks=sample_chunks,
            source_hash=source_hash,
        )


def test_delete_source_removes_all_source_chunks(
    populated_vector_store: VectorStore,
) -> None:
    deleted_count = populated_vector_store.delete_source("loan_policy.pdf")

    assert deleted_count == 2
    assert populated_vector_store.collection.count() == 0


def test_delete_source_returns_zero_for_unknown_source(
    vector_store: VectorStore,
) -> None:
    assert vector_store.delete_source("missing.md") == 0


def test_search_still_rejects_a_stored_chunk_without_content(
    populated_vector_store: VectorStore,
) -> None:
    populated_vector_store.collection.add(
        ids=["f" * 64],
        embeddings=[[0.6, 0.8]],
        metadatas=[{"source": "loan_policy.pdf"}],
    )

    with pytest.raises(RuntimeError, match="incomplete chunk data"):
        populated_vector_store.search("repayment")
