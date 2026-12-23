from sentence_transformers import CrossEncoder

from rag_engine.core.config import get_settings
from rag_engine.schemas.retrieval import FusedResult, RerankedResult


class RerankingService:
    """Rerank retrieved chunks using a cross-encoder model."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or get_settings().reranker_model_name
        self._model = CrossEncoder(self.model_name)

    def rerank(
        self,
        query: str,
        results: list[FusedResult],
        top_k: int | None = None,
    ) -> list[RerankedResult]:
        """Rerank retrieved chunks based on query-document relevance."""
        if not query.strip():
            raise ValueError("query cannot be empty or whitespace-only")

        if top_k is not None and not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")

        if not results:
            return []

        pairs = [(query, result.chunk.content) for result in results]

        scores = self._model.predict(pairs)

        if len(scores) != len(results):
            raise RuntimeError("reranker returned an unexpected number of scores")

        ranked_results = [
            RerankedResult(
                chunk=result.chunk,
                score=float(score),
            )
            for result, score in zip(results, scores, strict=True)
        ]

        ranked_results.sort(
            key=lambda result: result.score,
            reverse=True,
        )

        return ranked_results[:top_k] if top_k is not None else ranked_results
