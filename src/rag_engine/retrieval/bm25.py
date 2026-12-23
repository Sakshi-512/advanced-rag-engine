import re

from rank_bm25 import BM25Okapi

from rag_engine.core.config import get_settings
from rag_engine.schemas.chunk import Chunk
from rag_engine.schemas.retrieval import BM25Result


class BM25Retriever:
    """Retrieve document chunks using BM25 keyword relevance."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._tokenized_chunks: list[list[str]] = []
        self._index: BM25Okapi | None = None
        self._initialized = False

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Convert text into normalized searchable tokens."""
        return re.findall(r"\b[\w-]+\b", text.casefold())

    def build_index(self, chunks: list[Chunk]) -> None:
        """Build or replace the BM25 index using document chunks."""
        if not chunks:
            raise ValueError("chunks cannot be empty")

        tokenized_corpus = [self._tokenize(chunk.content) for chunk in chunks]

        if not any(tokenized_corpus):
            raise ValueError("chunks must contain searchable text")

        index = BM25Okapi(tokenized_corpus)

        self._chunks = list(chunks)
        self._tokenized_chunks = tokenized_corpus
        self._index = index
        self._initialized = True

    def clear_index(self) -> None:
        """Clear the index when the document collection is empty."""
        self._chunks = []
        self._tokenized_chunks = []
        self._index = None
        self._initialized = True

    def search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[BM25Result]:
        """Return the most relevant chunks for a keyword query."""
        if not query.strip():
            raise ValueError("query cannot be empty or whitespace-only")

        if not self._initialized:
            raise RuntimeError("BM25 index has not been built")

        if self._index is None:
            return []

        if top_k is None:
            top_k = get_settings().retrieval_top_k

        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")

        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        scores = self._index.get_scores(query_tokens)
        query_token_set = set(query_tokens)

        matching_indices = [
            index
            for index, tokens in enumerate(self._tokenized_chunks)
            if query_token_set.intersection(tokens)
        ]

        ranked_indices = sorted(
            matching_indices,
            key=lambda index: scores[index],
            reverse=True,
        )

        return [
            BM25Result(
                chunk=self._chunks[index],
                score=float(scores[index]),
            )
            for index in ranked_indices[:top_k]
        ]
