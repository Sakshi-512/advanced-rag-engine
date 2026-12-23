from rag_engine.schemas.chunk import Chunk
from rag_engine.schemas.retrieval import (
    BM25Result,
    FusedResult,
    RetrievedChunk,
)


class ReciprocalRankFusion:
    """Combine multiple retrieval rankings using Reciprocal Rank Fusion."""

    def __init__(self, k: int = 60) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")

        self.k = k

    def fuse(
        self,
        dense_results: list[RetrievedChunk],
        bm25_results: list[BM25Result],
        top_k: int = 5,
    ) -> list[FusedResult]:
        """Combine dense and BM25 rankings into one ranked result list."""
        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")

        scores: dict[str, float] = {}
        chunks: dict[str, Chunk] = {}

        for rank, dense_result in enumerate(dense_results, start=1):
            chunk = dense_result.chunk
            chunk_id = chunk.chunk_id

            scores[chunk_id] = scores.get(chunk_id, 0.0) + (1.0 / (self.k + rank))
            chunks[chunk_id] = chunk

        for rank, bm25_result in enumerate(bm25_results, start=1):
            chunk = bm25_result.chunk
            chunk_id = chunk.chunk_id

            scores[chunk_id] = scores.get(chunk_id, 0.0) + (1.0 / (self.k + rank))
            chunks[chunk_id] = chunk

        ranked_ids = sorted(
            scores,
            key=lambda chunk_id: scores[chunk_id],
            reverse=True,
        )

        return [
            FusedResult(
                chunk=chunks[chunk_id],
                score=scores[chunk_id],
            )
            for chunk_id in ranked_ids[:top_k]
        ]
