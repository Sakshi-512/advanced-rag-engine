from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from rag_engine.embeddings.service import EmbeddingService


@pytest.fixture
def mock_model() -> MagicMock:
    model = MagicMock()
    model.encode.return_value = np.array(
        [
            [0.6, 0.8],
            [0.8, 0.6],
        ],
        dtype=np.float32,
    )
    return model


@pytest.fixture
def embedding_service(mock_model: MagicMock) -> EmbeddingService:
    with patch(
        "rag_engine.embeddings.service.SentenceTransformer",
        return_value=mock_model,
    ):
        return EmbeddingService(model_name="test-model")


def test_embed_texts_returns_expected_embeddings(
    embedding_service: EmbeddingService,
) -> None:
    embeddings = embedding_service.embed_texts(["First document", "Second document"])

    assert len(embeddings) == 2
    assert len(embeddings[0]) == 2
    assert len(embeddings[1]) == 2


def test_embed_texts_returns_python_floats(
    embedding_service: EmbeddingService,
) -> None:
    embeddings = embedding_service.embed_texts(["First document"])

    assert all(isinstance(value, float) for embedding in embeddings for value in embedding)


def test_embed_texts_rejects_empty_list(
    embedding_service: EmbeddingService,
) -> None:
    with pytest.raises(ValueError, match="texts cannot be empty"):
        embedding_service.embed_texts([])


def test_embed_texts_rejects_whitespace(
    embedding_service: EmbeddingService,
) -> None:
    with pytest.raises(ValueError, match="whitespace-only"):
        embedding_service.embed_texts(["Valid text", "   "])


def test_embed_query_returns_expected_embedding(
    embedding_service: EmbeddingService,
    mock_model: MagicMock,
) -> None:
    mock_model.encode.return_value = np.array(
        [0.6, 0.8],
        dtype=np.float32,
    )

    embedding = embedding_service.embed_query("What is a loan?")

    assert len(embedding) == 2
    assert all(isinstance(value, float) for value in embedding)


def test_embed_query_rejects_empty_string(
    embedding_service: EmbeddingService,
) -> None:
    with pytest.raises(ValueError, match="query cannot be empty"):
        embedding_service.embed_query("")


def test_embed_query_rejects_whitespace(
    embedding_service: EmbeddingService,
) -> None:
    with pytest.raises(ValueError, match="whitespace-only"):
        embedding_service.embed_query("   ")


def test_embeddings_are_requested_as_normalized(
    embedding_service: EmbeddingService,
    mock_model: MagicMock,
) -> None:
    embedding_service.embed_texts(["First document"])

    mock_model.encode.assert_called_once_with(
        ["First document"],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
