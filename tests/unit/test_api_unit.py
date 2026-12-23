from typing import cast
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from rag_engine.api.app import create_app
from rag_engine.generation.pipeline import GenerationPipeline
from rag_engine.schemas.generation import CitationValidationResult, GenerationResult


def create_test_result() -> GenerationResult:
    return GenerationResult(
        answer="The maximum loan tenure is 60 months. [S1]",
        citation_validation=CitationValidationResult(
            is_valid=True,
            found_citations=["[S1]"],
            invalid_citations=[],
        ),
        abstained=False,
    )


def test_health_endpoint() -> None:
    pipeline = AsyncMock(spec=GenerationPipeline)
    app = create_app(cast(GenerationPipeline, pipeline))

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_query_endpoint() -> None:
    pipeline = AsyncMock(spec=GenerationPipeline)
    pipeline.generate.return_value = create_test_result()

    app = create_app(cast(GenerationPipeline, pipeline))

    with TestClient(app) as client:
        response = client.post(
            "/query",
            json={"query": "What is the maximum loan tenure?"},
        )

    assert response.status_code == 200
    assert response.json()["answer"] == "The maximum loan tenure is 60 months. [S1]"
    assert response.json()["abstained"] is False

    pipeline.generate.assert_awaited_once_with("What is the maximum loan tenure?")


def test_query_endpoint_rejects_empty_query() -> None:
    pipeline = AsyncMock(spec=GenerationPipeline)
    app = create_app(cast(GenerationPipeline, pipeline))

    with TestClient(app) as client:
        response = client.post(
            "/query",
            json={"query": "   "},
        )

    assert response.status_code == 422
    pipeline.generate.assert_not_awaited()


def test_query_endpoint_rejects_unexpected_fields() -> None:
    pipeline = AsyncMock(spec=GenerationPipeline)
    app = create_app(cast(GenerationPipeline, pipeline))

    with TestClient(app) as client:
        response = client.post(
            "/query",
            json={
                "query": "What is the maximum loan tenure?",
                "unexpected": "value",
            },
        )

    assert response.status_code == 422
    pipeline.generate.assert_not_awaited()
