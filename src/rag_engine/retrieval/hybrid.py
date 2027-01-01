from threading import RLock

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
        self._is_indexed = False
        self._indexed_version: str | None = None
        self._refresh_lock = RLock()

    def refresh_index(self) -> None:
        """Rebuild the BM25 index from the persistent vector store."""
        with self._refresh_lock:
            # Read the version first: a write after this point changes it again.
            version = self.vector_store.get_index_version()
            # Reopen first: another process may have replaced the collection.
            self.vector_store.reload()
            chunks = self.vector_store.get_all_chunks()

            if chunks:
                self.bm25_retriever.build_index(chunks)
            else:
                self.bm25_retriever.clear_index()

            # Reopen after reading, so the dense index is at least as new as the chunks.
            self.vector_store.reload()
            # Another process may have rebuilt the index with a different embedding model.
            self.vector_store.ensure_embedding_model_matches()
            self._indexed_version = version
            self._is_indexed = True

    def _is_stale(self) -> bool:
        return not self._is_indexed or (
            self.vector_store.get_index_version() != self._indexed_version
        )

    def _refresh_if_stale(self) -> None:
        """Refresh the indexes when the stored corpus changed, even in another process.

        Every write records a new index version, so this costs one small file read.
        """
        if not self._is_stale():
            return

        with self._refresh_lock:
            # Another thread may have refreshed while this one waited.
            if self._is_stale():
                self.refresh_index()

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

        self._refresh_if_stale()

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
