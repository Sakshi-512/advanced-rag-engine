import asyncio
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Annotated, Literal

import structlog
from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from rag_engine.api.schemas import HealthResponse, QueryRequest
from rag_engine.api.security import (
    SlidingWindowRateLimiter,
    is_valid_api_key,
    retry_after_header,
)
from rag_engine.core.config import Settings, get_settings
from rag_engine.core.logging import configure_logging
from rag_engine.embeddings.service import EmbeddingService
from rag_engine.evaluation.grounding import LLMGroundingEvaluator
from rag_engine.generation.citations import CitationValidator
from rag_engine.generation.pipeline import GenerationPipeline
from rag_engine.generation.prompt import PromptBuilder
from rag_engine.generation.providers.anthropic import AnthropicProvider
from rag_engine.generation.providers.base import (
    LLMProvider,
    LLMProviderError,
    LLMResponseError,
)
from rag_engine.reranking.service import RerankingService
from rag_engine.retrieval.bm25 import BM25Retriever
from rag_engine.retrieval.hybrid import HybridRetriever
from rag_engine.retrieval.pipeline import RetrievalPipeline
from rag_engine.schemas.generation import GenerationResult
from rag_engine.vectorstore.store import EmbeddingModelMismatchError, VectorStore

logger = logging.getLogger(__name__)

API_KEY_HEADER = "X-API-Key"
REQUEST_ID_HEADER = "X-Request-ID"
MAX_REQUEST_BODY_BYTES = 64 * 1024

_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,64}")
_QUIET_PATHS = frozenset({"/health", "/ready"})

ServingStatus = Literal["starting", "ready", "failed"]

# Builds the pipeline in a worker thread. It returns the pipeline and a cleanup callback.
PipelineFactory = Callable[[], tuple[GenerationPipeline, Callable[[], Awaitable[None]]]]


@dataclass
class ServingState:
    """Whether the application can answer queries, and the pipeline that answers them."""

    status: ServingStatus = "starting"
    pipeline: GenerationPipeline | None = None
    cleanups: list[Callable[[], Awaitable[None]]] = field(default_factory=list)


def build_generation_pipeline(
    llm_provider: LLMProvider,
) -> tuple[GenerationPipeline, VectorStore]:
    """Load the models and index, and connect all RAG components."""
    embedding_service = EmbeddingService()
    vector_store = VectorStore(embedding_service=embedding_service)

    try:
        vector_store.ensure_embedding_model_matches()

        hybrid_retriever = HybridRetriever(
            vector_store=vector_store,
            bm25_retriever=BM25Retriever(),
        )
        hybrid_retriever.refresh_index()

        retrieval_pipeline = RetrievalPipeline(
            hybrid_retriever=hybrid_retriever,
            reranking_service=RerankingService(),
        )
    except BaseException:
        vector_store.close()
        raise

    generation_pipeline = GenerationPipeline(
        retrieval_pipeline=retrieval_pipeline,
        prompt_builder=PromptBuilder(),
        llm_provider=llm_provider,
        citation_validator=CitationValidator(),
        grounding_evaluator=LLMGroundingEvaluator(llm_provider=llm_provider),
    )

    return generation_pipeline, vector_store


def _default_pipeline_factory(settings: Settings) -> PipelineFactory:
    """Check configuration now, and return a factory that loads the models later.

    Configuration errors raise immediately, so the server refuses to start instead of
    reporting itself as merely not ready.
    """
    llm_provider = AnthropicProvider()

    def factory() -> tuple[GenerationPipeline, Callable[[], Awaitable[None]]]:
        pipeline, vector_store = build_generation_pipeline(llm_provider)

        async def cleanup() -> None:
            vector_store.close()
            await llm_provider.aclose()

        return pipeline, cleanup

    return factory


def _check_security_settings(settings: Settings) -> None:
    if settings.api_key is None:
        if settings.environment == "production":
            raise RuntimeError(
                "RAG_API_KEY must be set when RAG_ENVIRONMENT is production, "
                "so that the query endpoint is not open to anyone."
            )

        logger.warning("RAG_API_KEY is not set, so API key authentication is disabled")

    if settings.rate_limit_requests == 0:
        logger.warning("RAG_RATE_LIMIT_REQUESTS is 0, so rate limiting is disabled")


def create_app(
    generation_pipeline: GenerationPipeline | None = None,
    *,
    pipeline_factory: PipelineFactory | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """Create the FastAPI application.

    Pass generation_pipeline to serve a ready pipeline, or pipeline_factory to control
    how it is built. By default the models load in the background after startup, so
    liveness checks pass while /ready reports that loading is still in progress.
    """
    settings = get_settings()
    serving = ServingState()

    rate_limiter = (
        SlidingWindowRateLimiter(
            max_requests=settings.rate_limit_requests,
            window_seconds=settings.rate_limit_window_seconds,
            clock=clock,
        )
        if settings.rate_limit_requests > 0
        else None
    )

    async def load(factory: PipelineFactory) -> None:
        try:
            pipeline, cleanup = await asyncio.to_thread(factory)
        except Exception:
            serving.status = "failed"
            logger.exception("Loading the RAG pipeline failed; queries will not be served")
            return

        serving.cleanups.append(cleanup)
        serving.pipeline = pipeline
        serving.status = "ready"
        logger.info("RAG pipeline loaded; ready to serve queries")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings)
        _check_security_settings(settings)

        loading: asyncio.Task[None] | None = None

        if generation_pipeline is not None:
            serving.pipeline = generation_pipeline
            serving.status = "ready"
        else:
            factory = pipeline_factory or _default_pipeline_factory(settings)
            loading = asyncio.create_task(load(factory))

        try:
            yield
        finally:
            if loading is not None:
                # A model load cannot be interrupted, so shutdown waits for it to end.
                await loading

            serving.status = "starting"
            serving.pipeline = None

            for cleanup in serving.cleanups:
                await cleanup()

            serving.cleanups.clear()

    application = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="A hybrid retrieval-augmented generation API.",
        lifespan=lifespan,
    )
    application.state.serving = serving

    @application.middleware("http")
    async def log_requests(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        supplied_id = request.headers.get(REQUEST_ID_HEADER, "")
        request_id = supplied_id if _REQUEST_ID_PATTERN.fullmatch(supplied_id) else uuid.uuid4().hex
        started = time.perf_counter()

        with structlog.contextvars.bound_contextvars(request_id=request_id):
            content_length = request.headers.get("content-length", "")

            if content_length.isdigit() and int(content_length) > MAX_REQUEST_BODY_BYTES:
                response: Response = JSONResponse(
                    status_code=413,
                    content={"detail": "The request body is too large."},
                )
            else:
                response = await call_next(request)

            response.headers[REQUEST_ID_HEADER] = request_id

            # Only metadata is logged: never the query text or any header values.
            logger.log(
                logging.DEBUG if request.url.path in _QUIET_PATHS else logging.INFO,
                "request completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )

        return response

    def enforce_rate_limit(request: Request) -> None:
        if rate_limiter is None:
            return

        client_id = request.client.host if request.client else "unknown"
        wait_seconds = rate_limiter.check(client_id)

        if wait_seconds is not None:
            logger.warning("Rate limit exceeded")
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please try again later.",
                headers={"Retry-After": retry_after_header(wait_seconds)},
            )

    api_key_header = APIKeyHeader(
        name=API_KEY_HEADER,
        auto_error=False,
        description="Required when RAG_API_KEY is configured.",
    )

    def require_api_key(
        provided: Annotated[str | None, Security(api_key_header)],
    ) -> None:
        if settings.api_key is None:
            return

        if not is_valid_api_key(provided, settings.api_key):
            raise HTTPException(
                status_code=401,
                detail="A valid API key is required in the X-API-Key header.",
                headers={"WWW-Authenticate": "APIKey"},
            )

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["Health"],
        summary="Liveness: the process is running",
    )
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            application=settings.app_name,
        )

    @application.get(
        "/ready",
        response_model=HealthResponse,
        tags=["Health"],
        summary="Readiness: queries can be served",
        responses={503: {"model": HealthResponse}},
    )
    async def readiness() -> JSONResponse:
        body = HealthResponse(status=serving.status, application=settings.app_name)

        return JSONResponse(
            status_code=200 if serving.status == "ready" else 503,
            content=body.model_dump(),
        )

    @application.post(
        "/query",
        response_model=GenerationResult,
        tags=["RAG"],
        dependencies=[Depends(enforce_rate_limit), Depends(require_api_key)],
        responses={
            401: {"description": "Missing or invalid API key"},
            429: {"description": "Rate limit exceeded"},
            502: {"description": "The language model failed or gave an incomplete answer"},
            503: {"description": "The application is not ready"},
            504: {"description": "The language model timed out"},
        },
    )
    async def query(payload: QueryRequest) -> GenerationResult:
        pipeline = serving.pipeline

        if serving.status != "ready" or pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="The application is not ready to process requests.",
            )

        try:
            return await pipeline.generate(payload.query)

        # LLMTimeoutError is a TimeoutError, so provider timeouts are handled here too.
        except TimeoutError as exc:
            logger.warning("The query timed out", exc_info=True)
            raise HTTPException(
                status_code=504,
                detail="The request timed out. Please try again.",
            ) from exc

        except LLMResponseError as exc:
            logger.warning("The language model response was unusable", exc_info=True)
            raise HTTPException(
                status_code=502,
                detail="The language model returned an incomplete or invalid answer.",
            ) from exc

        except LLMProviderError as exc:
            logger.error("The language model request failed", exc_info=True)
            raise HTTPException(
                status_code=502,
                detail="The language model service failed. Please try again.",
            ) from exc

        except EmbeddingModelMismatchError as exc:
            logger.error("The index needs re-ingestion", exc_info=True)
            raise HTTPException(
                status_code=503,
                detail="The document index must be rebuilt before queries can be served.",
            ) from exc

        except Exception as exc:
            logger.exception("RAG query failed")
            raise HTTPException(
                status_code=500,
                detail="The query could not be processed. Please try again.",
            ) from exc

    return application


app = create_app()
