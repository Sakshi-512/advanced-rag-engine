import hashlib

import pytest

from rag_engine.retrieval.bm25 import BM25Retriever
from rag_engine.schemas.chunk import Chunk


def create_chunk(content: str, index: int = 0) -> Chunk:
    """Create a valid chunk for testing."""
    content_hash = hashlib.sha256(content.encode()).hexdigest()
    document_id = hashlib.sha256(b"test-document").hexdigest()

    chunk_id = hashlib.sha256(f"{document_id}:{index}:{content_hash}".encode()).hexdigest()

    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        content=content,
        source="test-policy.txt",
        file_type="txt",
        page_number=None,
        chunk_index=index,
        start_char=0,
        end_char=len(content),
        content_hash=content_hash,
    )


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    return [
        create_chunk(
            "Income verification requires salary slips and bank statements.",
            0,
        ),
        create_chunk(
            "Property valuation includes legal and technical verification.",
            1,
        ),
        create_chunk(
            "Monthly loan repayment depends on the agreed instalment schedule.",
            2,
        ),
    ]


@pytest.fixture
def retriever(sample_chunks: list[Chunk]) -> BM25Retriever:
    instance = BM25Retriever()
    instance.build_index(sample_chunks)
    return instance


def test_build_index(retriever: BM25Retriever) -> None:
    assert retriever._index is not None
    assert len(retriever._chunks) == 3


def test_search_returns_relevant_chunk_first(retriever: BM25Retriever) -> None:
    results = retriever.search("income verification salary")

    assert len(results) > 0
    assert results[0].chunk.chunk_index == 0


def test_search_is_case_insensitive(retriever: BM25Retriever) -> None:
    results = retriever.search("INCOME VERIFICATION")

    assert len(results) > 0
    assert results[0].chunk.chunk_index == 0


def test_search_respects_top_k(retriever: BM25Retriever) -> None:
    results = retriever.search("verification", top_k=1)

    assert len(results) <= 1


def test_search_uses_configured_default_top_k(retriever: BM25Retriever) -> None:
    results = retriever.search("verification")

    assert len(results) <= 20


def test_search_returns_results_in_descending_score_order(
    retriever: BM25Retriever,
) -> None:
    results = retriever.search("income salary verification")

    scores = [result.score for result in results]

    assert scores == sorted(scores, reverse=True)


def test_search_preserves_original_chunk(
    retriever: BM25Retriever,
    sample_chunks: list[Chunk],
) -> None:
    results = retriever.search("income salary")

    assert results[0].chunk == sample_chunks[0]


def test_search_returns_empty_for_unmatched_query(retriever: BM25Retriever) -> None:
    results = retriever.search("quantum astronomy")

    assert results == []


def test_search_returns_empty_when_query_has_no_tokens(
    retriever: BM25Retriever,
) -> None:
    results = retriever.search("!!! ???")

    assert results == []


@pytest.mark.parametrize("query", ["", " ", "\n", "\t"])
def test_search_rejects_empty_query(
    retriever: BM25Retriever,
    query: str,
) -> None:
    with pytest.raises(ValueError, match="query cannot be empty"):
        retriever.search(query)


@pytest.mark.parametrize("top_k", [0, -1, 101])
def test_search_rejects_invalid_top_k(
    retriever: BM25Retriever,
    top_k: int,
) -> None:
    with pytest.raises(ValueError, match="top_k must be between"):
        retriever.search("income", top_k=top_k)


def test_build_index_rejects_empty_chunks() -> None:
    retriever = BM25Retriever()

    with pytest.raises(ValueError, match="chunks cannot be empty"):
        retriever.build_index([])


def test_build_index_rejects_unsearchable_corpus() -> None:
    retriever = BM25Retriever()
    chunks = [create_chunk("!!! ???")]

    with pytest.raises(ValueError, match="searchable text"):
        retriever.build_index(chunks)


def test_search_rejects_unbuilt_index() -> None:
    retriever = BM25Retriever()

    with pytest.raises(RuntimeError, match="index has not been built"):
        retriever.search("income")


def test_clear_index_resets_index_state(retriever: BM25Retriever) -> None:
    retriever.clear_index()

    assert retriever._chunks == []
    assert retriever._tokenized_chunks == []
    assert retriever._index is None
    assert retriever._initialized is True


def test_search_returns_empty_after_clearing_index(
    retriever: BM25Retriever,
) -> None:
    retriever.clear_index()

    assert retriever.search("income verification") == []


def test_search_returns_matching_chunks_with_negative_bm25_scores() -> None:
    chunks = [
        create_chunk("alpha beta", 0),
        create_chunk("alpha gamma", 1),
        create_chunk("beta gamma", 2),
    ]

    retriever = BM25Retriever()
    retriever.build_index(chunks)

    results = retriever.search("alpha")

    assert len(results) == 2
    assert {result.chunk.chunk_index for result in results} == {0, 1}
    assert all(result.score < 0 for result in results)
