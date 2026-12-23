from rag_engine.core.config import get_settings
from rag_engine.retrieval.bm25 import BM25Retriever
from rag_engine.retrieval.fusion import ReciprocalRankFusion
from rag_engine.schemas.retrieval import FusedResult
from rag_engine.vectorstore.store import VectorStore


class HybridRetriever:
    """Retrieve relevant chunks using dense and BM25 retrieval."""

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever,
        fusion: ReciprocalRankFusion | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.fusion = fusion or ReciprocalRankFusion()

    def refresh_index(self) -> None:
        """Rebuild the BM25 index from the persistent vector store."""
        chunks = self.vector_store.get_all_chunks()

        if not chunks:
            self.bm25_retriever.clear_index()
            return

        self.bm25_retriever.build_index(chunks)

    def search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[FusedResult]:
        """Retrieve and fuse results from dense and keyword search."""
        if not query.strip():
            raise ValueError("query cannot be empty or whitespace-only")

        if top_k is None:
            top_k = get_settings().retrieval_top_k

        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")

        dense_results = self.vector_store.search(
            query=query,
            top_k=top_k,
        )

        bm25_results = self.bm25_retriever.search(
            query=query,
            top_k=top_k,
        )

        return self.fusion.fuse(
            dense_results=dense_results,
            bm25_results=bm25_results,
            top_k=top_k,
        )
