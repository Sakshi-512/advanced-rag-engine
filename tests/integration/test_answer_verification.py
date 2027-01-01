import json
from unittest.mock import MagicMock

import httpx
import httpx2
import pytest
from fake_claude import FakeClaude, Reply, message
from fastapi.testclient import TestClient

from rag_engine.api.app import create_app
from rag_engine.evaluation.grounding import LLMGroundingEvaluator
from rag_engine.generation.citations import CitationValidator
from rag_engine.generation.pipeline import GenerationPipeline
from rag_engine.generation.prompt import PromptBuilder
from rag_engine.schemas.chunk import Chunk
from rag_engine.schemas.retrieval import RerankedResult

ANSWER = "STATUS: ANSWERABLE\nThe minimum age is 21 [S1]."


def grounding(*verdicts: str) -> str:
    """Build a grounding model response with one claim per verdict."""
    return json.dumps(
        {
            "claims": [
                {
                    "claim": "The minimum age is 21.",
                    "verdict": verdict,
                    "evidence_source_ids": ["[S1]"],
                    "explanation": "Compared with the policy.",
                }
                for verdict in verdicts
            ]
        }
    )


def ask(*llm_responses: Reply) -> httpx.Response:
    """Send one query through the real pipeline and Anthropic SDK with scripted replies."""
    chunk = Chunk(
        chunk_id="a" * 64,
        document_id="b" * 64,
        content="Applicants must be at least 21 years old.",
        source="policy.md",
        file_type="md",
        chunk_index=0,
        start_char=0,
        end_char=41,
        content_hash="c" * 64,
    )
    retrieval = MagicMock()
    retrieval.search.return_value = [RerankedResult(chunk=chunk, score=1.0)] * 2
    llm = FakeClaude(*llm_responses).provider()

    pipeline = GenerationPipeline(
        retrieval_pipeline=retrieval,
        prompt_builder=PromptBuilder(),
        llm_provider=llm,
        citation_validator=CitationValidator(),
        grounding_evaluator=LLMGroundingEvaluator(llm),
    )

    with TestClient(create_app(pipeline)) as client:
        return client.post("/query", json={"query": "What is the minimum age?"})


def test_supported_answer_is_verified() -> None:
    body = ask(ANSWER, grounding("SUPPORTED")).json()

    assert body["grounding_evaluation"]["overall_verdict"] == "SUPPORTED"
    assert body["grounding_evaluation"]["is_grounded"] is True
    assert body["verification_status"] == "VERIFIED"
    assert body["is_verified"] is True


@pytest.mark.parametrize("verdict", ["CONTRADICTED", "INSUFFICIENT"])
def test_ungrounded_answer_is_returned_but_not_verified(verdict: str) -> None:
    response = ask(ANSWER, grounding("SUPPORTED", verdict))
    body = response.json()

    assert response.status_code == 200
    assert body["answer"] == "The minimum age is 21 [S1]."
    assert body["grounding_evaluation"]["overall_verdict"] == verdict
    assert body["grounding_evaluation"]["is_grounded"] is False
    assert body["verification_status"] == "FAILED"
    assert body["is_verified"] is False


@pytest.mark.parametrize("citation", ["[S7]", ""])
def test_bad_citations_are_not_verified_even_when_claims_are_supported(citation: str) -> None:
    body = ask(f"STATUS: ANSWERABLE\nAge is 21 {citation}", grounding("SUPPORTED")).json()

    assert body["grounding_evaluation"]["is_grounded"] is True
    assert body["verification_status"] == "FAILED"
    assert body["is_verified"] is False


@pytest.mark.parametrize(
    "grounding_response",
    [
        "This is not JSON.",
        '{"claims": [',
        "[]",
        grounding("SUPPORTED").replace("[S1]", "[S9]"),
        "```json\n" + grounding("SUPPORTED") + "\n```\nTrailing text",
        httpx2.ReadTimeout("timed out"),
        httpx2.ConnectError("connection refused"),
        529,
        message(content=[{"type": "thinking", "thinking": "", "signature": "sig"}]),
        message('{"claims": [', stop_reason="max_tokens"),
    ],
)
def test_grounding_failure_keeps_the_answer_unverified(
    grounding_response: str | Exception,
) -> None:
    response = ask(ANSWER, grounding_response)
    body = response.json()

    assert response.status_code == 200
    assert body["answer"] == "The minimum age is 21 [S1]."
    assert body["grounding_evaluation"] is None
    assert body["verification_status"] == "UNAVAILABLE"
    assert body["is_verified"] is False


def test_abstention_is_not_presented_as_verified() -> None:
    body = ask("STATUS: ABSTAIN").json()

    assert body["abstained"] is True
    assert body["verification_status"] == "NOT_APPLICABLE"
    assert body["is_verified"] is False


@pytest.mark.parametrize(
    "error",
    [
        httpx2.ReadTimeout("timed out"),
        httpx2.ConnectTimeout("timed out"),
        504,
    ],
)
def test_upstream_timeout_returns_504(error: Reply) -> None:
    assert ask(error).status_code == 504


@pytest.mark.parametrize(
    "error",
    [
        # The SDK's timeout error is a subclass of its connection error.
        httpx2.ConnectError("connection refused"),
        429,
        500,
    ],
)
def test_other_upstream_errors_are_not_reported_as_timeouts(error: Reply) -> None:
    response = ask(error)

    assert response.status_code == 502
    assert response.json()["detail"] == "The language model service failed. Please try again."


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_incomplete_answer_is_not_returned(stop_reason: str) -> None:
    """A truncated answer must not be shown as if it were complete."""
    response = ask(message("STATUS: ANSWERABLE\nThe minimum age is", stop_reason=stop_reason))

    assert response.status_code == 502
    assert "answer" not in response.json()


@pytest.mark.parametrize("reply", ["The minimum age is 21 [S1].", "STATUS: MAYBE\nAge 21 [S1]."])
def test_malformed_answer_is_reported_as_bad_gateway(reply: str) -> None:
    response = ask(reply)

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "The language model returned an incomplete or invalid answer."
    )


def test_off_topic_question_abstains_without_calling_claude() -> None:
    """With no relevant evidence, the pipeline abstains before any language model call."""
    claude = FakeClaude()
    pipeline = GenerationPipeline(
        retrieval_pipeline=MagicMock(search=MagicMock(return_value=[])),
        prompt_builder=PromptBuilder(),
        llm_provider=claude.provider(),
        citation_validator=CitationValidator(),
        grounding_evaluator=LLMGroundingEvaluator(claude.provider()),
    )

    with TestClient(create_app(pipeline)) as client:
        body = client.post("/query", json={"query": "What is the capital of Japan?"}).json()

    assert body["abstained"] is True
    assert body["verification_status"] == "NOT_APPLICABLE"
    assert claude.requests == []


def test_grouped_citations_are_verified_through_the_api() -> None:
    body = ask(
        "STATUS: ANSWERABLE\nThe minimum age is 21 [S1, S2].",
        grounding("SUPPORTED").replace("[S1]", "[S1, S2]"),
    ).json()

    assert body["citation_validation"]["found_citations"] == ["[S1]", "[S2]"]
    assert body["grounding_evaluation"]["claims"][0]["evidence_source_ids"] == ["[S1]", "[S2]"]
    assert body["verification_status"] == "VERIFIED"
    assert body["is_verified"] is True


@pytest.mark.parametrize(
    ("citation", "invalid"), [("[S1, S999]", ["[S999]"]), ("[S1] [S1; S2]", ["[S1; S2]"])]
)
def test_bad_grouped_citations_are_not_verified(citation: str, invalid: list[str]) -> None:
    body = ask(f"STATUS: ANSWERABLE\nAge is 21 {citation}.", grounding("SUPPORTED")).json()

    assert body["citation_validation"]["invalid_citations"] == invalid
    assert body["grounding_evaluation"]["is_grounded"] is True
    assert body["verification_status"] == "FAILED"
    assert body["is_verified"] is False


def test_grouped_citations_do_not_hide_a_contradiction() -> None:
    body = ask("STATUS: ANSWERABLE\nAge is 18 [S1, S2].", grounding("CONTRADICTED")).json()

    assert body["citation_validation"]["is_valid"] is True
    assert body["verification_status"] == "FAILED"
