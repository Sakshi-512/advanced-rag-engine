from unittest.mock import AsyncMock, MagicMock

import pytest

from rag_engine.generation.pipeline import GenerationPipeline
from rag_engine.schemas.generation import (
    ChatMessage,
    CitationValidationResult,
    GenerationResult,
)
from rag_engine.schemas.grounding import (
    ClaimEvaluation,
    GroundingEvaluationResult,
)
from rag_engine.schemas.retrieval import RerankedResult


@pytest.fixture
def dependencies():
    retrieval_pipeline = MagicMock()
    prompt_builder = MagicMock()
    llm_provider = MagicMock()
    citation_validator = MagicMock()
    grounding_evaluator = MagicMock()

    retrieved_result = MagicMock(spec=RerankedResult)
    retrieval_pipeline.search.return_value = [retrieved_result]

    messages = [
        ChatMessage(role="system", content="Answer using the evidence."),
        ChatMessage(role="user", content="What is RAG?"),
    ]
    prompt_builder.build.return_value = messages

    llm_provider.generate = AsyncMock(
        return_value="STATUS: ANSWERABLE\nRAG combines retrieval with generation [S1]."
    )

    citation_validator.validate.return_value = CitationValidationResult(
        is_valid=True,
        found_citations=["[S1]"],
        invalid_citations=[],
    )

    grounding_result = GroundingEvaluationResult(
        claims=[
            ClaimEvaluation(
                claim="RAG combines retrieval with generation.",
                verdict="SUPPORTED",
                evidence_source_ids=["[S1]"],
                explanation="The retrieved evidence supports this claim.",
            )
        ]
    )

    grounding_evaluator.evaluate = AsyncMock(return_value=grounding_result)

    pipeline = GenerationPipeline(
        retrieval_pipeline=retrieval_pipeline,
        prompt_builder=prompt_builder,
        llm_provider=llm_provider,
        citation_validator=citation_validator,
        grounding_evaluator=grounding_evaluator,
    )

    return {
        "pipeline": pipeline,
        "retrieval": retrieval_pipeline,
        "prompt_builder": prompt_builder,
        "llm_provider": llm_provider,
        "citation_validator": citation_validator,
        "grounding_evaluator": grounding_evaluator,
        "grounding_result": grounding_result,
        "retrieved_result": retrieved_result,
        "messages": messages,
    }


@pytest.mark.asyncio
async def test_generate_returns_structured_result(dependencies):
    result = await dependencies["pipeline"].generate("What is RAG?")

    assert isinstance(result, GenerationResult)
    assert result.answer == "RAG combines retrieval with generation [S1]."
    assert result.citation_validation.is_valid is True
    assert result.abstained is False
    assert result.grounding_evaluation == dependencies["grounding_result"]
    assert result.grounding_evaluation.overall_verdict == "SUPPORTED"
    assert result.grounding_evaluation.is_grounded is True


@pytest.mark.asyncio
async def test_generate_calls_components_with_correct_data(dependencies):
    result = await dependencies["pipeline"].generate("What is RAG?")

    dependencies["retrieval"].search.assert_called_once_with("What is RAG?")

    dependencies["prompt_builder"].build.assert_called_once_with(
        query="What is RAG?",
        results=[dependencies["retrieved_result"]],
    )

    dependencies["llm_provider"].generate.assert_awaited_once_with(dependencies["messages"])

    dependencies["citation_validator"].validate.assert_called_once_with(
        answer=result.answer,
        results=[dependencies["retrieved_result"]],
        abstained=False,
    )

    dependencies["grounding_evaluator"].evaluate.assert_awaited_once_with(
        query="What is RAG?",
        answer=result.answer,
        results=[dependencies["retrieved_result"]],
    )


@pytest.mark.asyncio
async def test_generate_preserves_invalid_citations(dependencies):
    dependencies["citation_validator"].validate.return_value = CitationValidationResult(
        is_valid=False,
        found_citations=["[S1]", "[S9]"],
        invalid_citations=["[S9]"],
    )

    result = await dependencies["pipeline"].generate("What is RAG?")

    assert result.citation_validation.is_valid is False
    assert result.citation_validation.invalid_citations == ["[S9]"]
    assert result.abstained is False
    assert result.grounding_evaluation == dependencies["grounding_result"]

    dependencies["grounding_evaluator"].evaluate.assert_awaited_once()


@pytest.mark.asyncio
async def test_generate_detects_model_abstention(dependencies):
    dependencies[
        "llm_provider"
    ].generate.return_value = (
        "STATUS: ABSTAIN\nThe retrieved documents do not contain enough information."
    )

    result = await dependencies["pipeline"].generate("What is RAG?")

    assert result.abstained is True
    assert result.answer == "The retrieved documents do not contain enough information."
    assert result.grounding_evaluation is None

    dependencies["citation_validator"].validate.assert_called_once_with(
        answer=result.answer,
        results=[dependencies["retrieved_result"]],
        abstained=True,
    )

    dependencies["grounding_evaluator"].evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_generate_abstains_when_retrieval_returns_no_results(dependencies):
    dependencies["retrieval"].search.return_value = []
    dependencies["citation_validator"].validate.return_value = CitationValidationResult(
        is_valid=True,
        found_citations=[],
        invalid_citations=[],
    )

    result = await dependencies["pipeline"].generate("What is RAG?")

    assert result.answer == GenerationPipeline.ABSTENTION_MESSAGE
    assert result.abstained is True
    assert result.citation_validation.is_valid is True
    assert result.citation_validation.found_citations == []
    assert result.citation_validation.invalid_citations == []
    assert result.grounding_evaluation is None

    dependencies["retrieval"].search.assert_called_once_with("What is RAG?")
    dependencies["prompt_builder"].build.assert_not_called()
    dependencies["llm_provider"].generate.assert_not_awaited()
    dependencies["grounding_evaluator"].evaluate.assert_not_awaited()

    dependencies["citation_validator"].validate.assert_called_once_with(
        answer=GenerationPipeline.ABSTENTION_MESSAGE,
        results=[],
        abstained=True,
    )


@pytest.mark.asyncio
async def test_generate_rejects_invalid_model_status(dependencies):
    dependencies["llm_provider"].generate.return_value = "Here is the answer without a status."

    with pytest.raises(RuntimeError, match="unrecognized response status"):
        await dependencies["pipeline"].generate("What is RAG?")

    dependencies["citation_validator"].validate.assert_not_called()
    dependencies["grounding_evaluator"].evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_generate_rejects_empty_model_answer(dependencies):
    dependencies["llm_provider"].generate.return_value = "STATUS: ANSWERABLE\n"

    with pytest.raises(RuntimeError, match="invalid response format"):
        await dependencies["pipeline"].generate("What is RAG?")

    dependencies["citation_validator"].validate.assert_not_called()
    dependencies["grounding_evaluator"].evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_generate_rejects_empty_query(dependencies):
    with pytest.raises(ValueError, match="query cannot be empty"):
        await dependencies["pipeline"].generate("   ")

    dependencies["retrieval"].search.assert_not_called()
    dependencies["grounding_evaluator"].evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_generate_propagates_provider_errors(dependencies):
    dependencies["llm_provider"].generate.side_effect = RuntimeError("Provider unavailable")

    with pytest.raises(RuntimeError, match="Provider unavailable"):
        await dependencies["pipeline"].generate("What is RAG?")

    dependencies["citation_validator"].validate.assert_not_called()
    dependencies["grounding_evaluator"].evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_generate_propagates_grounding_evaluator_errors(dependencies):
    dependencies["grounding_evaluator"].evaluate.side_effect = RuntimeError(
        "Grounding evaluator unavailable"
    )

    with pytest.raises(RuntimeError, match="Grounding evaluator unavailable"):
        await dependencies["pipeline"].generate("What is RAG?")

    dependencies["citation_validator"].validate.assert_called_once()
    dependencies["grounding_evaluator"].evaluate.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_line",
    [
        "**STATUS: ANSWERABLE**",
        "**STATUS:** ANSWERABLE",
        "STATUS: ANSWERABLE.",
        "Status: Answerable",
        "  status :  answerable  ",
        "\n\nSTATUS: ANSWERABLE",
        "`STATUS: ANSWERABLE`",
        "## STATUS: ANSWERABLE",
        "STATUS: ANSWERABLE\r",
    ],
)
async def test_generate_accepts_harmless_status_formatting(dependencies, status_line):
    dependencies["llm_provider"].generate.return_value = f"{status_line}\n**RAG** helps [S1]."

    result = await dependencies["pipeline"].generate("What is RAG?")

    assert result.abstained is False
    assert result.answer == "**RAG** helps [S1]."


@pytest.mark.asyncio
@pytest.mark.parametrize("response", ["STATUS: ABSTAIN", "**Status: Abstain.**\n  \n"])
async def test_generate_accepts_abstention_without_explanation(dependencies, response):
    dependencies["llm_provider"].generate.return_value = response

    result = await dependencies["pipeline"].generate("What is RAG?")

    assert result.abstained is True
    assert result.answer == GenerationPipeline.ABSTENTION_MESSAGE
    dependencies["grounding_evaluator"].evaluate.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        "STATUS: ANSWERABLE or ABSTAIN\nAn answer.",
        "STATUS: NOT ANSWERABLE\nAn answer.",
        "STATUS: UNANSWERABLE\nAn answer.",
        "STATUS:\nAn answer.",
        "ANSWERABLE\nAn answer.",
        "The STATUS: ANSWERABLE\nAn answer.",
        "STATUS: ANSWERABLE\nSTATUS: ABSTAIN\nAn answer.",
        "STATUS: ABSTAIN\nNot enough evidence.\n**Status: Answerable**\nAn answer.",
        "**STATUS: ANSWERABLE**\n  ",
        "",
    ],
)
async def test_generate_rejects_ambiguous_responses(dependencies, response):
    dependencies["llm_provider"].generate.return_value = response

    with pytest.raises(RuntimeError):
        await dependencies["pipeline"].generate("What is RAG?")
