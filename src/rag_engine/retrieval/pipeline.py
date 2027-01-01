from typing import Final

from rag_engine.core.config import get_settings
from rag_engine.reranking.service import RerankingService
from rag_engine.retrieval.hybrid import HybridRetriever
from rag_engine.schemas.retrieval import RerankedResult


class _UseSettings:
    """Marker for a value read from the application settings."""


USE_SETTINGS: Final = _UseSettings()


class RetrievalPipeline:
    """Orchestrate hybrid retrieval and cross-encoder reranking."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranking_service: RerankingService,
        min_score: float | None | _UseSettings = USE_SETTINGS,
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.reranking_service = reranking_service
        # Reranked chunks below this score are dropped; None keeps every chunk.
        self.min_score = (
            get_settings().rerank_min_score if isinstance(min_score, _UseSettings) else min_score
        )

    def search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[RerankedResult]:
        """Retrieve candidates and return the most relevant reranked chunks.

        Returns an empty list when no candidate is relevant enough, so that callers
        abstain instead of answering from unrelated text.
        """
        if not query.strip():
            raise ValueError("query cannot be empty or whitespace-only")

        settings = get_settings()

        if top_k is None:
            top_k = settings.rerank_top_k

        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")

        candidates = self.hybrid_retriever.search(
            query=query,
            top_k=settings.retrieval_top_k,
        )

        reranked = self.reranking_service.rerank(
            query=query,
            results=candidates,
            top_k=top_k,
        )

        if self.min_score is None:
            return reranked

        return [result for result in reranked if result.score >= self.min_score]
