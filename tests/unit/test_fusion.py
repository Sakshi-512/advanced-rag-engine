import hashlib

import pytest

from rag_engine.retrieval.fusion import ReciprocalRankFusion
from rag_engine.schemas.chunk import Chunk
from rag_engine.schemas.retrieval import BM25Result, RetrievedChunk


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
        create_chunk("Income verification policy", 0),
        create_chunk("Property valuation policy", 1),
        create_chunk("Loan repayment policy", 2),
    ]


@pytest.fixture
def fusion() -> ReciprocalRankFusion:
    return ReciprocalRankFusion(k=60)


def test_fuses_dense_and_bm25_rankings(
    fusion: ReciprocalRankFusion,
    sample_chunks: list[Chunk],
) -> None:
    dense = [
        RetrievedChunk(chunk=sample_chunks[0], distance=0.1),
        RetrievedChunk(chunk=sample_chunks[1], distance=0.2),
    ]

    bm25 = [
        BM25Result(chunk=sample_chunks[1], score=2.5),
        BM25Result(chunk=sample_chunks[2], score=1.5),
    ]

    results = fusion.fuse(dense, bm25)

    assert [result.chunk for result in results] == [
        sample_chunks[1],
        sample_chunks[0],
        sample_chunks[2],
    ]


def test_shared_chunk_receives_score_from_both_rankings(
    fusion: ReciprocalRankFusion,
    sample_chunks: list[Chunk],
) -> None:
    dense = [
        RetrievedChunk(chunk=sample_chunks[0], distance=0.1),
    ]

    bm25 = [
        BM25Result(chunk=sample_chunks[0], score=3.0),
    ]

    results = fusion.fuse(dense, bm25)

    assert len(results) == 1
    assert results[0].score == pytest.approx(2 / 61)


def test_calculates_rrf_scores_correctly(
    fusion: ReciprocalRankFusion,
    sample_chunks: list[Chunk],
) -> None:
    dense = [
        RetrievedChunk(chunk=sample_chunks[0], distance=0.1),
        RetrievedChunk(chunk=sample_chunks[1], distance=0.2),
    ]

    bm25 = [
        BM25Result(chunk=sample_chunks[1], score=3.0),
        BM25Result(chunk=sample_chunks[2], score=2.0),
    ]

    results = fusion.fuse(dense, bm25)

    scores = {result.chunk.chunk_id: result.score for result in results}

    assert scores[sample_chunks[0].chunk_id] == pytest.approx(1 / 61)
    assert scores[sample_chunks[1].chunk_id] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[sample_chunks[2].chunk_id] == pytest.approx(1 / 62)


def test_results_are_sorted_by_fused_score(
    fusion: ReciprocalRankFusion,
    sample_chunks: list[Chunk],
) -> None:
    dense = [
        RetrievedChunk(chunk=sample_chunks[0], distance=0.1),
        RetrievedChunk(chunk=sample_chunks[1], distance=0.2),
    ]

    bm25 = [
        BM25Result(chunk=sample_chunks[1], score=3.0),
        BM25Result(chunk=sample_chunks[0], score=2.0),
    ]

    results = fusion.fuse(dense, bm25)
    scores = [result.score for result in results]

    assert scores == sorted(scores, reverse=True)


def test_does_not_return_duplicate_chunks(
    fusion: ReciprocalRankFusion,
    sample_chunks: list[Chunk],
) -> None:
    dense = [
        RetrievedChunk(chunk=sample_chunks[0], distance=0.1),
    ]

    bm25 = [
        BM25Result(chunk=sample_chunks[0], score=3.0),
    ]

    results = fusion.fuse(dense, bm25)

    assert len(results) == 1


def test_respects_top_k(
    fusion: ReciprocalRankFusion,
    sample_chunks: list[Chunk],
) -> None:
    dense = [RetrievedChunk(chunk=chunk, distance=0.1) for chunk in sample_chunks]

    results = fusion.fuse(dense, [], top_k=2)

    assert len(results) == 2


def test_handles_empty_rankings(
    fusion: ReciprocalRankFusion,
) -> None:
    assert fusion.fuse([], []) == []


def test_handles_only_dense_results(
    fusion: ReciprocalRankFusion,
    sample_chunks: list[Chunk],
) -> None:
    dense = [
        RetrievedChunk(chunk=sample_chunks[0], distance=0.1),
    ]

    results = fusion.fuse(dense, [])

    assert len(results) == 1
    assert results[0].chunk == sample_chunks[0]


def test_handles_only_bm25_results(
    fusion: ReciprocalRankFusion,
    sample_chunks: list[Chunk],
) -> None:
    bm25 = [
        BM25Result(chunk=sample_chunks[0], score=2.0),
    ]

    results = fusion.fuse([], bm25)

    assert len(results) == 1
    assert results[0].chunk == sample_chunks[0]


def test_rejects_invalid_rrf_constant() -> None:
    with pytest.raises(ValueError, match="k must be at least 1"):
        ReciprocalRankFusion(k=0)


@pytest.mark.parametrize("top_k", [0, -1, 101])
def test_rejects_invalid_top_k(
    fusion: ReciprocalRankFusion,
    top_k: int,
) -> None:
    with pytest.raises(ValueError, match="top_k must be between"):
        fusion.fuse([], [], top_k=top_k)
