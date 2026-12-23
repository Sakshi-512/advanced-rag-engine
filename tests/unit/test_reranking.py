import hashlib
from unittest.mock import MagicMock

import numpy as np
import pytest

from rag_engine.reranking.service import RerankingService
from rag_engine.schemas.chunk import Chunk
from rag_engine.schemas.retrieval import FusedResult


def create_chunk(content: str, index: int) -> Chunk:
    """Create a valid test chunk."""
    content_hash = hashlib.sha256(content.encode()).hexdigest()
    document_id = hashlib.sha256(b"reranking-test").hexdigest()

    return Chunk(
        chunk_id=hashlib.sha256(f"{document_id}:{index}:{content_hash}".encode()).hexdigest(),
        document_id=document_id,
        content=content,
        source="test-policy.txt",
        file_type="txt",
        page_number=None,
        chunk_index=index,
        start_char=0,
        end_char=len(content),
        content_hash=content_hash,
    )


@pytest.fixture
def fused_results() -> list[FusedResult]:
    return [
        FusedResult(chunk=create_chunk("Loan repayment information", 0), score=0.03),
        FusedResult(chunk=create_chunk("Income verification documents", 1), score=0.02),
        FusedResult(chunk=create_chunk("Property valuation details", 2), score=0.01),
    ]


@pytest.fixture
def reranker(monkeypatch: pytest.MonkeyPatch) -> RerankingService:
    fake_model = MagicMock()
    fake_model.predict.return_value = np.array([0.2, 0.9, 0.4])

    monkeypatch.setattr(
        "rag_engine.reranking.service.CrossEncoder",
        lambda model_name: fake_model,
    )

    return RerankingService(model_name="test-model")


def test_reranks_results_by_score(
    reranker: RerankingService,
    fused_results: list[FusedResult],
) -> None:
    results = reranker.rerank("income verification", fused_results)

    assert [result.chunk.chunk_index for result in results] == [1, 2, 0]
    assert [result.score for result in results] == [0.9, 0.4, 0.2]


def test_rerank_respects_top_k(
    reranker: RerankingService,
    fused_results: list[FusedResult],
) -> None:
    results = reranker.rerank("income verification", fused_results, top_k=2)

    assert len(results) == 2


def test_rerank_returns_empty_for_empty_results(
    reranker: RerankingService,
) -> None:
    assert reranker.rerank("income verification", []) == []


@pytest.mark.parametrize("query", ["", " ", "\n", "\t"])
def test_rerank_rejects_empty_query(
    reranker: RerankingService,
    fused_results: list[FusedResult],
    query: str,
) -> None:
    with pytest.raises(ValueError, match="query cannot be empty"):
        reranker.rerank(query, fused_results)


@pytest.mark.parametrize("top_k", [0, -1, 101])
def test_rerank_rejects_invalid_top_k(
    reranker: RerankingService,
    fused_results: list[FusedResult],
    top_k: int,
) -> None:
    with pytest.raises(ValueError, match="top_k must be between"):
        reranker.rerank("income", fused_results, top_k=top_k)


def test_rerank_handles_negative_scores(
    reranker: RerankingService,
    fused_results: list[FusedResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reranker._model.predict = lambda pairs: np.array([-0.2, -0.8, -0.4])

    results = reranker.rerank("income", fused_results)

    assert [result.chunk.chunk_index for result in results] == [0, 2, 1]
