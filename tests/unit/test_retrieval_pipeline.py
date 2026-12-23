from unittest.mock import MagicMock

import pytest

from rag_engine.core.config import Settings
from rag_engine.retrieval.pipeline import RetrievalPipeline


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    configured_settings = Settings(
        _env_file=None,
        retrieval_top_k=20,
        rerank_top_k=5,
    )

    monkeypatch.setattr(
        "rag_engine.retrieval.pipeline.get_settings",
        lambda: configured_settings,
    )

    return configured_settings


@pytest.fixture
def pipeline() -> RetrievalPipeline:
    hybrid_retriever = MagicMock()
    reranking_service = MagicMock()

    return RetrievalPipeline(
        hybrid_retriever=hybrid_retriever,
        reranking_service=reranking_service,
    )


def test_pipeline_uses_configured_top_k(
    pipeline: RetrievalPipeline,
    settings: Settings,
) -> None:
    pipeline.search("income verification")

    pipeline.hybrid_retriever.search.assert_called_once_with(
        query="income verification",
        top_k=settings.retrieval_top_k,
    )

    pipeline.reranking_service.rerank.assert_called_once_with(
        query="income verification",
        results=pipeline.hybrid_retriever.search.return_value,
        top_k=settings.rerank_top_k,
    )


def test_pipeline_respects_custom_top_k(
    pipeline: RetrievalPipeline,
    settings: Settings,
) -> None:
    pipeline.search("income verification", top_k=3)

    pipeline.reranking_service.rerank.assert_called_once_with(
        query="income verification",
        results=pipeline.hybrid_retriever.search.return_value,
        top_k=3,
    )


@pytest.mark.parametrize("query", ["", " ", "\n", "\t"])
def test_pipeline_rejects_empty_query(
    pipeline: RetrievalPipeline,
    settings: Settings,
    query: str,
) -> None:
    with pytest.raises(ValueError, match="query cannot be empty"):
        pipeline.search(query)

    pipeline.hybrid_retriever.search.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1, 101])
def test_pipeline_rejects_invalid_top_k(
    pipeline: RetrievalPipeline,
    settings: Settings,
    top_k: int,
) -> None:
    with pytest.raises(ValueError, match="top_k must be between"):
        pipeline.search("income verification", top_k=top_k)

    pipeline.hybrid_retriever.search.assert_not_called()
