import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from rag_engine.api.schemas import HealthResponse, QueryRequest
from rag_engine.core.config import get_settings
from rag_engine.embeddings.service import EmbeddingService
from rag_engine.evaluation.grounding import LLMGroundingEvaluator
from rag_engine.generation.citations import CitationValidator
from rag_engine.generation.pipeline import GenerationPipeline
from rag_engine.generation.prompt import PromptBuilder
from rag_engine.generation.providers.anthropic import AnthropicProvider
from rag_engine.reranking.service import RerankingService
from rag_engine.retrieval.bm25 import BM25Retriever
from rag_engine.retrieval.hybrid import HybridRetriever
from rag_engine.retrieval.pipeline import RetrievalPipeline
from rag_engine.schemas.generation import GenerationResult
from rag_engine.vectorstore.store import VectorStore

logger = logging.getLogger(__name__)


def build_generation_pipeline() -> tuple[GenerationPipeline, AnthropicProvider]:
    """Construct and connect all RAG components."""
    settings = get_settings()

    if settings.llm_provider not in (None, "anthropic"):
        raise ValueError(
            "Only the Anthropic LLM provider is currently implemented. "
            "Set RAG_LLM_PROVIDER=anthropic."
        )

    embedding_service = EmbeddingService()
    vector_store = VectorStore(embedding_service=embedding_service)

    bm25_retriever = BM25Retriever()

    hybrid_retriever = HybridRetriever(
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
    )
    hybrid_retriever.refresh_index()

    reranking_service = RerankingService()

    retrieval_pipeline = RetrievalPipeline(
        hybrid_retriever=hybrid_retriever,
        reranking_service=reranking_service,
    )

    llm_provider = AnthropicProvider()

    grounding_evaluator = LLMGroundingEvaluator(
        llm_provider=llm_provider,
    )

    generation_pipeline = GenerationPipeline(
        retrieval_pipeline=retrieval_pipeline,
        prompt_builder=PromptBuilder(),
        llm_provider=llm_provider,
        citation_validator=CitationValidator(),
        grounding_evaluator=grounding_evaluator,
    )

    return generation_pipeline, llm_provider


def create_app(
    generation_pipeline: GenerationPipeline | None = None,
) -> FastAPI:
    """Create the FastAPI application."""

    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        provider: AnthropicProvider | None = None
        app.state.ready = False

        try:
            if generation_pipeline is None:
                pipeline, provider = build_generation_pipeline()
            else:
                pipeline = generation_pipeline

            app.state.generation_pipeline = pipeline
            app.state.ready = True

            yield
        finally:
            app.state.ready = False

            if provider is not None:
                await provider.aclose()

    application = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="A hybrid retrieval-augmented generation API.",
        lifespan=lifespan,
    )

    application.state.ready = False

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["Health"],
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
    )
    async def readiness(request: Request) -> HealthResponse:
        if not request.app.state.ready:
            raise HTTPException(
                status_code=503,
                detail="The application is not ready to process requests.",
            )

        return HealthResponse(
            status="ready",
            application=settings.app_name,
        )

    @application.post(
        "/query",
        response_model=GenerationResult,
        tags=["RAG"],
    )
    async def query(
        payload: QueryRequest,
        request: Request,
    ) -> GenerationResult:
        if not request.app.state.ready:
            raise HTTPException(
                status_code=503,
                detail="The application is not ready to process requests.",
            )

        pipeline: GenerationPipeline = request.app.state.generation_pipeline

        try:
            return await pipeline.generate(payload.query)

        except TimeoutError as exc:
            logger.exception("RAG query timed out")

            raise HTTPException(
                status_code=504,
                detail="The request timed out. Please try again.",
            ) from exc

        except Exception as exc:
            logger.exception("RAG query failed")

            raise HTTPException(
                status_code=500,
                detail="The query could not be processed. Please try again.",
            ) from exc

    return application


app = create_app()
