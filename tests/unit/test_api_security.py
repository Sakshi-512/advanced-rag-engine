import json
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from typing import cast
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from rag_engine.api.app import create_app
from rag_engine.api.security import SlidingWindowRateLimiter, is_valid_api_key
from rag_engine.generation.pipeline import GenerationPipeline
from rag_engine.schemas.generation import CitationValidationResult, GenerationResult
from rag_engine.vectorstore.store import EmbeddingModelMismatchError

API_KEY = "test-client-key-0123456789"
QUERY = {"query": "What is the minimum applicant age?"}


def answer() -> GenerationResult:
    return GenerationResult(
        answer="Applicants must be 21. [S1]",
        citation_validation=CitationValidationResult(
            is_valid=True, found_citations=["[S1]"], invalid_citations=[]
        ),
        abstained=False,
    )


def fake_pipeline() -> AsyncMock:
    pipeline = AsyncMock(spec=GenerationPipeline)
    pipeline.generate.return_value = answer()
    return pipeline


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make_app(
    pipeline: AsyncMock | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    return create_app(cast(GenerationPipeline, pipeline or fake_pipeline()), clock=clock)


@pytest.fixture
def with_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_API_KEY", API_KEY)


@pytest.mark.usefixtures("with_api_key")
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
def test_query_rejects_missing_or_wrong_api_key(headers: dict[str, str]) -> None:
    pipeline = fake_pipeline()

    with TestClient(make_app(pipeline)) as client:
        response = client.post("/query", json=QUERY, headers=headers)

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "APIKey"
    pipeline.generate.assert_not_awaited()


@pytest.mark.usefixtures("with_api_key")
def test_query_accepts_correct_api_key() -> None:
    with TestClient(make_app()) as client:
        response = client.post("/query", json=QUERY, headers={"X-API-Key": API_KEY})

    assert response.status_code == 200
    assert response.json()["answer"] == "Applicants must be 21. [S1]"


@pytest.mark.usefixtures("with_api_key")
def test_health_checks_do_not_need_an_api_key() -> None:
    with TestClient(make_app()) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200


def test_development_without_api_key_allows_queries() -> None:
    with TestClient(make_app()) as client:
        assert client.post("/query", json=QUERY).status_code == 200


def test_production_refuses_to_start_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_ENVIRONMENT", "production")

    with pytest.raises(RuntimeError, match="RAG_API_KEY"):
        with TestClient(make_app()):
            pass


def test_production_starts_with_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_ENVIRONMENT", "production")
    monkeypatch.setenv("RAG_API_KEY", API_KEY)

    with TestClient(make_app()) as client:
        assert client.get("/ready").json()["status"] == "ready"


def test_rate_limit_returns_429_with_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_RATE_LIMIT_REQUESTS", "2")
    monkeypatch.setenv("RAG_RATE_LIMIT_WINDOW_SECONDS", "60")
    clock = FakeClock()
    pipeline = fake_pipeline()

    with TestClient(make_app(pipeline, clock)) as client:
        assert client.post("/query", json=QUERY).status_code == 200
        clock.now += 10
        assert client.post("/query", json=QUERY).status_code == 200

        limited = client.post("/query", json=QUERY)
        assert limited.status_code == 429
        # The first request leaves the window 50 seconds from now.
        assert limited.headers["Retry-After"] == "50"

        clock.now += 50
        assert client.post("/query", json=QUERY).status_code == 200

    assert pipeline.generate.await_count == 3


@pytest.mark.usefixtures("with_api_key")
def test_rate_limit_also_counts_requests_with_wrong_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Limiting before authentication slows down attempts to guess the key."""
    monkeypatch.setenv("RAG_RATE_LIMIT_REQUESTS", "3")

    with TestClient(make_app(clock=FakeClock())) as client:
        statuses = [
            client.post("/query", json=QUERY, headers={"X-API-Key": f"guess-{n}"}).status_code
            for n in range(4)
        ]

    assert statuses == [401, 401, 401, 429]


def test_rate_limit_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_RATE_LIMIT_REQUESTS", "0")

    with TestClient(make_app(clock=FakeClock())) as client:
        assert all(client.post("/query", json=QUERY).status_code == 200 for _ in range(40))


def test_health_checks_are_not_rate_limited(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_RATE_LIMIT_REQUESTS", "1")

    with TestClient(make_app(clock=FakeClock())) as client:
        assert all(client.get("/health").status_code == 200 for _ in range(5))


@pytest.mark.parametrize(
    "payload",
    [{}, {"query": ""}, {"query": "   "}, {"query": "x" * 10_001}, {"query": "a", "top_k": 3}],
)
def test_invalid_queries_are_rejected(payload: dict[str, object]) -> None:
    pipeline = fake_pipeline()

    with TestClient(make_app(pipeline)) as client:
        assert client.post("/query", json=payload).status_code == 422

    pipeline.generate.assert_not_awaited()


def test_oversized_request_body_is_rejected() -> None:
    with TestClient(make_app()) as client:
        response = client.post(
            "/query",
            content=json.dumps({"query": "a" * 70_000}),
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 413


def test_index_needing_rebuild_returns_503() -> None:
    pipeline = fake_pipeline()
    pipeline.generate.side_effect = EmbeddingModelMismatchError("rebuild the index")

    with TestClient(make_app(pipeline)) as client:
        response = client.post("/query", json=QUERY)

    assert response.status_code == 503
    assert "rebuild the index" not in response.text


def test_request_id_is_returned_and_a_safe_supplied_id_is_kept() -> None:
    with TestClient(make_app()) as client:
        generated = client.get("/health").headers["X-Request-ID"]
        kept = client.get("/health", headers={"X-Request-ID": "trace-42"}).headers["X-Request-ID"]
        replaced = client.get("/health", headers={"X-Request-ID": "bad id\n"}).headers[
            "X-Request-ID"
        ]

    assert len(generated) == 32
    assert kept == "trace-42"
    assert replaced != "bad id\n"


@pytest.mark.usefixtures("with_api_key")
def test_logs_contain_no_query_text_or_keys(caplog: pytest.LogCaptureFixture) -> None:
    pipeline = fake_pipeline()
    pipeline.generate.side_effect = RuntimeError("boom")
    secret_query = {"query": "my account number is 99887766"}

    with caplog.at_level(logging.DEBUG):
        with TestClient(make_app(pipeline)) as client:
            client.post("/query", json=secret_query, headers={"X-API-Key": API_KEY})
            client.post("/query", json=secret_query, headers={"X-API-Key": "wrong-key-value"})

    logged = "\n".join(record.getMessage() + str(record.__dict__) for record in caplog.records)

    assert "request completed" in logged
    assert "99887766" not in logged
    assert API_KEY not in logged
    assert "wrong-key-value" not in logged


def wait_for_status(client: TestClient, status: str) -> None:
    deadline = time.monotonic() + 10

    while client.get("/ready").json()["status"] != status:
        assert time.monotonic() < deadline, f"/ready never reported {status}"
        time.sleep(0.01)


def test_readiness_reports_starting_then_ready_while_models_load() -> None:
    release = threading.Event()
    cleaned_up = threading.Event()
    pipeline = fake_pipeline()

    async def cleanup() -> None:
        cleaned_up.set()

    def factory() -> tuple[GenerationPipeline, Callable[[], Awaitable[None]]]:
        release.wait(timeout=10)
        return cast(GenerationPipeline, pipeline), cleanup

    with TestClient(create_app(pipeline_factory=factory)) as client:
        assert client.get("/health").status_code == 200

        starting = client.get("/ready")
        assert starting.status_code == 503
        assert starting.json()["status"] == "starting"
        assert client.post("/query", json=QUERY).status_code == 503

        release.set()
        wait_for_status(client, "ready")

        assert client.get("/ready").status_code == 200
        assert client.post("/query", json=QUERY).status_code == 200

    assert cleaned_up.is_set()


def test_readiness_reports_failure_when_models_cannot_load() -> None:
    def factory() -> tuple[GenerationPipeline, Callable[[], Awaitable[None]]]:
        raise OSError("model files are missing")

    with TestClient(create_app(pipeline_factory=factory)) as client:
        wait_for_status(client, "failed")

        assert client.get("/ready").status_code == 503
        assert client.get("/health").status_code == 200
        assert client.post("/query", json=QUERY).status_code == 503


def test_missing_llm_key_stops_startup() -> None:
    """Configuration errors stop the server instead of leaving it permanently unready."""
    with pytest.raises(ValueError, match="RAG_LLM_API_KEY"):
        with TestClient(create_app()):
            pass


def test_rate_limiter_tracks_clients_separately() -> None:
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(max_requests=1, window_seconds=10, clock=clock)

    assert limiter.check("a") is None
    assert limiter.check("b") is None
    assert limiter.check("a") == 10

    clock.now += 10
    assert limiter.check("a") is None


def test_rate_limiter_rejects_invalid_limits() -> None:
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(max_requests=0, window_seconds=10)

    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(max_requests=1, window_seconds=0)


@pytest.mark.parametrize(
    ("provided", "expected"),
    [(API_KEY, True), (API_KEY + "x", False), ("", False), (None, False), ("ключ", False)],
)
def test_api_key_comparison(provided: str | None, expected: bool) -> None:
    assert is_valid_api_key(provided, SecretStr(API_KEY)) is expected
