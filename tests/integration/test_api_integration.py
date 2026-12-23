from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from rag_engine.api.app import create_app
from rag_engine.schemas.generation import (
    CitationValidationResult,
    GenerationResult,
)


@pytest.fixture
def generation_result() -> GenerationResult:
    return GenerationResult(
        answer="The maximum is generally 40% [S1].",
        citation_validation=CitationValidationResult(
            is_valid=True,
            found_citations=["[S1]"],
            invalid_citations=[],
            missing_citations=False,
        ),
        abstained=False,
        grounding_evaluation=None,
    )


@pytest.fixture
def client(
    generation_result: GenerationResult,
) -> tuple[TestClient, MagicMock]:
    pipeline = MagicMock()
    pipeline.generate = AsyncMock(return_value=generation_result)

    app = create_app(generation_pipeline=pipeline)
    test_client = TestClient(app)

    return test_client, pipeline


def test_health_endpoint(client: tuple[TestClient, MagicMock]) -> None:
    test_client, _ = client

    with test_client:
        response = test_client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["application"] == "Advanced RAG Engine"


def test_readiness_endpoint(client: tuple[TestClient, MagicMock]) -> None:
    test_client, _ = client

    with test_client:
        response = test_client.get("/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_query_endpoint_returns_generation_result(
    client: tuple[TestClient, MagicMock],
    generation_result: GenerationResult,
) -> None:
    test_client, pipeline = client

    with test_client:
        response = test_client.post(
            "/query",
            json={"query": "What is the maximum debt obligation?"},
        )

    assert response.status_code == 200
    assert response.json()["answer"] == generation_result.answer
    assert response.json()["abstained"] is False
    assert response.json()["citation_validation"]["is_valid"] is True

    pipeline.generate.assert_awaited_once_with("What is the maximum debt obligation?")


def test_query_endpoint_returns_abstention(
    client: tuple[TestClient, MagicMock],
) -> None:
    test_client, pipeline = client

    abstention_result = GenerationResult(
        answer="The available documents do not contain this information.",
        citation_validation=CitationValidationResult(
            is_valid=True,
            found_citations=[],
            invalid_citations=[],
            missing_citations=False,
        ),
        abstained=True,
        grounding_evaluation=None,
    )

    pipeline.generate.return_value = abstention_result

    with test_client:
        response = test_client.post(
            "/query",
            json={"query": "What is the capital of Japan?"},
        )

    assert response.status_code == 200
    assert response.json()["abstained"] is True
    assert response.json()["grounding_evaluation"] is None


@pytest.mark.parametrize("query", ["", " ", "\n", "\t"])
def test_query_endpoint_rejects_empty_query(
    client: tuple[TestClient, MagicMock],
    query: str,
) -> None:
    test_client, pipeline = client

    with test_client:
        response = test_client.post(
            "/query",
            json={"query": query},
        )

    assert response.status_code == 422
    pipeline.generate.assert_not_awaited()


def test_query_endpoint_rejects_oversized_query(
    client: tuple[TestClient, MagicMock],
) -> None:
    test_client, pipeline = client

    with test_client:
        response = test_client.post(
            "/query",
            json={"query": "a" * 10_001},
        )

    assert response.status_code == 422
    pipeline.generate.assert_not_awaited()


def test_query_endpoint_rejects_unexpected_fields(
    client: tuple[TestClient, MagicMock],
) -> None:
    test_client, pipeline = client

    with test_client:
        response = test_client.post(
            "/query",
            json={
                "query": "What is the loan policy?",
                "unexpected": "value",
            },
        )

    assert response.status_code == 422
    pipeline.generate.assert_not_awaited()


def test_query_endpoint_strips_surrounding_whitespace(
    client: tuple[TestClient, MagicMock],
) -> None:
    test_client, pipeline = client

    with test_client:
        response = test_client.post(
            "/query",
            json={"query": "  What is the loan policy?  "},
        )

    assert response.status_code == 200
    pipeline.generate.assert_awaited_once_with("What is the loan policy?")


def test_query_endpoint_handles_timeout(
    client: tuple[TestClient, MagicMock],
) -> None:
    test_client, pipeline = client
    pipeline.generate.side_effect = TimeoutError

    with test_client:
        response = test_client.post(
            "/query",
            json={"query": "What is the loan policy?"},
        )

    assert response.status_code == 504
    assert response.json()["detail"] == ("The request timed out. Please try again.")


def test_query_endpoint_handles_unexpected_error(
    client: tuple[TestClient, MagicMock],
) -> None:
    test_client, pipeline = client
    pipeline.generate.side_effect = RuntimeError("Internal database details")

    with test_client:
        response = test_client.post(
            "/query",
            json={"query": "What is the loan policy?"},
        )

    assert response.status_code == 500
    assert response.json()["detail"] == ("The query could not be processed. Please try again.")
    assert "Internal database details" not in response.text
