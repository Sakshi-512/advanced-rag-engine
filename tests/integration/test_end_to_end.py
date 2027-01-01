"""The whole system on the sample documents, with real models and a scripted Claude.

Ingestion runs as a separate process, as users run it. Embedding, BM25, fusion and
reranking use the real models; only the Anthropic API is replaced by a fake transport.
"""

import os
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path

import pytest
from fake_claude import FakeClaude
from fastapi.testclient import TestClient

from rag_engine.api.app import build_generation_pipeline, create_app
from rag_engine.core.config import get_settings
from rag_engine.evaluation.benchmark import evaluate_abstention
from rag_engine.generation.pipeline import GenerationPipeline
from rag_engine.reranking.service import RerankingService
from rag_engine.retrieval.bm25 import BM25Retriever
from rag_engine.retrieval.hybrid import HybridRetriever
from rag_engine.retrieval.pipeline import RetrievalPipeline
from rag_engine.schemas.evaluation import AbstentionDataset, EvaluationDataset
from rag_engine.vectorstore.store import VectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION = PROJECT_ROOT / "data" / "evaluation"

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture(scope="module")
def sample_index(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Ingest the sample documents once, in a separate process, into a temporary index."""
    index = tmp_path_factory.mktemp("index")
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("RAG_", "ANTHROPIC_"))
    }
    environment["RAG_CHROMA_PERSIST_DIRECTORY"] = str(index)
    environment["PYTHONPATH"] = str(PROJECT_ROOT / "src")

    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "ingest_documents.py"),
            "--input",
            str(PROJECT_ROOT / "data" / "documents"),
        ],
        cwd=index,
        env=environment,
        check=True,
        capture_output=True,
        timeout=300,
    )
    return index


@pytest.fixture
def use_index(sample_index: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("RAG_CHROMA_PERSIST_DIRECTORY", str(sample_index))
    get_settings.cache_clear()
    yield sample_index


@pytest.fixture
def unfiltered_pipeline(use_index: Path) -> Iterator[RetrievalPipeline]:
    store = VectorStore()
    hybrid = HybridRetriever(vector_store=store, bm25_retriever=BM25Retriever())
    yield RetrievalPipeline(
        hybrid_retriever=hybrid, reranking_service=RerankingService(), min_score=None
    )
    store.close()


def test_relevance_cutoff_keeps_every_relevant_chunk_and_rejects_off_topic_questions(
    unfiltered_pipeline: RetrievalPipeline,
) -> None:
    """The default cutoff sits in the gap between the two groups in the sample data."""
    dataset = EvaluationDataset.model_validate_json(
        (EVALUATION / "retrieval_dataset.json").read_text(encoding="utf-8")
    )
    abstention = AbstentionDataset.model_validate_json(
        (EVALUATION / "abstention_dataset.json").read_text(encoding="utf-8")
    )
    min_score = get_settings().rerank_min_score
    assert min_score is not None

    result = evaluate_abstention(
        unfiltered_retriever=unfiltered_pipeline.search,
        dataset=dataset,
        off_topic_queries=abstention.off_topic,
        min_score=min_score,
    )

    assert result.answerable_with_evidence_rate == 1.0
    assert result.relevant_chunks_kept_rate == 1.0
    assert result.off_topic_rejected_rate == 1.0
    # Margins on both sides, so the test fails before the cutoff is borderline.
    assert result.lowest_relevant_score is not None
    assert result.highest_off_topic_score is not None
    assert result.lowest_relevant_score - min_score > 2
    assert min_score - result.highest_off_topic_score > 2


def serve_sample_index(claude: FakeClaude) -> TestClient:
    llm = claude.provider()

    def factory() -> tuple[GenerationPipeline, Callable[[], Awaitable[None]]]:
        pipeline, store = build_generation_pipeline(llm)

        async def cleanup() -> None:
            store.close()

        return pipeline, cleanup

    return TestClient(create_app(pipeline_factory=factory))


def wait_until_ready(client: TestClient) -> None:
    for _ in range(600):
        status = client.get("/ready").json()["status"]
        if status != "starting":
            assert status == "ready"
            return
        time.sleep(0.1)

    raise AssertionError("the application did not become ready")


@pytest.mark.usefixtures("use_index")
def test_answer_is_generated_cited_and_verified_from_retrieved_documents() -> None:
    grounding = (
        '{"claims": [{"claim": "Applicants must be at least 21 years old.", '
        '"verdict": "SUPPORTED", "evidence_source_ids": ["S1"], '
        '"explanation": "Stated in the policy."}]}'
    )
    claude = FakeClaude(
        "STATUS: ANSWERABLE\nApplicants must be at least 21 years old [S1].",
        "```json\n" + grounding + "\n```",
    )

    with serve_sample_index(claude) as client:
        wait_until_ready(client)
        response = client.post(
            "/query", json={"query": "What is the minimum age for a personal loan applicant?"}
        )

    body = response.json()
    assert response.status_code == 200
    assert body["verification_status"] == "VERIFIED"
    assert body["citation_validation"]["found_citations"] == ["[S1]"]

    # The answer prompt carried the retrieved evidence, labelled as sources.
    prompt = str(claude.bodies()[0]["messages"])
    assert "[S1]" in prompt
    assert "21" in prompt


@pytest.mark.usefixtures("use_index")
def test_off_topic_question_abstains_without_calling_claude() -> None:
    claude = FakeClaude()

    with serve_sample_index(claude) as client:
        wait_until_ready(client)
        body = client.post("/query", json={"query": "Who won the 2018 FIFA World Cup?"}).json()

    assert body["abstained"] is True
    assert body["verification_status"] == "NOT_APPLICABLE"
    assert claude.requests == []
