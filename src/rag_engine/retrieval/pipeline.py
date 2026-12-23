from rag_engine.core.config import get_settings
from rag_engine.reranking.service import RerankingService
from rag_engine.retrieval.hybrid import HybridRetriever
from rag_engine.schemas.retrieval import RerankedResult


class RetrievalPipeline:
    """Orchestrate hybrid retrieval and cross-encoder reranking."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranking_service: RerankingService,
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.reranking_service = reranking_service

    def search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[RerankedResult]:
        """Retrieve candidates and return the most relevant reranked chunks."""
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

        return self.reranking_service.rerank(
            query=query,
            results=candidates,
            top_k=top_k,
        )
