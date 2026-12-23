from sentence_transformers import SentenceTransformer

from rag_engine.core.config import get_settings


class EmbeddingService:
    """Generate vector embeddings for text using Sentence Transformers."""

    def __init__(self, model_name: str | None = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model_name
        self.model = SentenceTransformer(self.model_name)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized embeddings for multiple texts."""
        if not texts:
            raise ValueError("texts cannot be empty")

        if any(not text.strip() for text in texts):
            raise ValueError("texts cannot contain empty or whitespace-only values")

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return [[float(value) for value in embedding] for embedding in embeddings.tolist()]

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized embedding for a single query."""
        if not query.strip():
            raise ValueError("query cannot be empty or whitespace-only")

        embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return [float(value) for value in embedding.tolist()]
