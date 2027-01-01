from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from rag_engine.evaluation.grounding import LLMGroundingEvaluator
from rag_engine.schemas.grounding import GroundingEvaluationResult


@pytest.fixture
def dependencies():
    provider = SimpleNamespace(
        generate=AsyncMock(
            return_value=(
                '{"claims": [{"claim": "Applicants must be aged 21–60.", '
                '"verdict": "SUPPORTED", '
                '"evidence_source_ids": ["[S1]"], '
                '"explanation": "The document explicitly states this age range."}]}'
            )
        )
    )

    retrieved_result = SimpleNamespace(
        chunk=SimpleNamespace(
            source="loan_policy.pdf",
            page_number=3,
            content="Personal loan applicants must be aged 21–60.",
        )
    )

    evaluator = LLMGroundingEvaluator(provider)

    return {
        "provider": provider,
        "result": retrieved_result,
        "evaluator": evaluator,
    }


@pytest.mark.asyncio
async def test_evaluate_returns_structured_result(dependencies):
    result = await dependencies["evaluator"].evaluate(
        query="What is the eligible age range?",
        answer="Applicants must be aged 21–60. [S1]",
        results=[dependencies["result"]],
    )

    assert isinstance(result, GroundingEvaluationResult)
    assert result.overall_verdict == "SUPPORTED"
    assert result.is_grounded is True
    assert len(result.claims) == 1
    assert result.claims[0].evidence_source_ids == ["[S1]"]


@pytest.mark.asyncio
async def test_evaluate_sends_question_answer_and_evidence(dependencies):
    await dependencies["evaluator"].evaluate(
        query="What is the eligible age range?",
        answer="Applicants must be aged 21–60. [S1]",
        results=[dependencies["result"]],
    )

    dependencies["provider"].generate.assert_awaited_once()

    messages = dependencies["provider"].generate.await_args.args[0]

    assert messages[0].role == "system"
    assert messages[1].role == "user"
    assert "What is the eligible age range?" in messages[1].content
    assert "Applicants must be aged 21–60." in messages[1].content
    assert "[S1]" in messages[1].content
    assert "loan_policy.pdf" in messages[1].content


@pytest.mark.asyncio
async def test_evaluate_preserves_contradicted_verdict(dependencies):
    dependencies["provider"].generate.return_value = (
        '{"claims": [{"claim": "Applicants can be aged 18.", '
        '"verdict": "CONTRADICTED", '
        '"evidence_source_ids": ["[S1]"], '
        '"explanation": "The document specifies a minimum age of 21."}]}'
    )

    result = await dependencies["evaluator"].evaluate(
        query="What is the minimum age?",
        answer="Applicants can be aged 18. [S1]",
        results=[dependencies["result"]],
    )

    assert result.overall_verdict == "CONTRADICTED"
    assert result.is_grounded is False


@pytest.mark.asyncio
async def test_evaluate_accepts_insufficient_evidence(dependencies):
    dependencies["provider"].generate.return_value = (
        '{"claims": [{"claim": "Applicants need a credit score of 750.", '
        '"verdict": "INSUFFICIENT", '
        '"evidence_source_ids": ["[S1]"], '
        '"explanation": "The document does not mention a credit score."}]}'
    )

    result = await dependencies["evaluator"].evaluate(
        query="What credit score is required?",
        answer="Applicants need a credit score of 750.",
        results=[dependencies["result"]],
    )

    assert result.overall_verdict == "INSUFFICIENT"
    assert result.is_grounded is False


@pytest.mark.asyncio
async def test_evaluate_rejects_invalid_json(dependencies):
    dependencies["provider"].generate.return_value = "This is not JSON."

    with pytest.raises(RuntimeError, match="invalid JSON response"):
        await dependencies["evaluator"].evaluate(
            query="What is the eligible age range?",
            answer="Applicants must be aged 21–60.",
            results=[dependencies["result"]],
        )


@pytest.mark.asyncio
async def test_evaluate_rejects_unknown_evidence_ids(dependencies):
    dependencies["provider"].generate.return_value = (
        '{"claims": [{"claim": "Applicants must be aged 21–60.", '
        '"verdict": "SUPPORTED", '
        '"evidence_source_ids": ["[S9]"], '
        '"explanation": "The evidence supports the claim."}]}'
    )

    with pytest.raises(RuntimeError, match="unknown evidence IDs"):
        await dependencies["evaluator"].evaluate(
            query="What is the eligible age range?",
            answer="Applicants must be aged 21–60.",
            results=[dependencies["result"]],
        )


@pytest.mark.asyncio
async def test_evaluate_rejects_supported_claim_without_evidence(dependencies):
    dependencies["provider"].generate.return_value = (
        '{"claims": [{"claim": "Applicants must be aged 21–60.", '
        '"verdict": "SUPPORTED", '
        '"evidence_source_ids": [], '
        '"explanation": "The claim is supported."}]}'
    )

    with pytest.raises(RuntimeError, match="must reference evidence"):
        await dependencies["evaluator"].evaluate(
            query="What is the eligible age range?",
            answer="Applicants must be aged 21–60.",
            results=[dependencies["result"]],
        )


@pytest.mark.asyncio
async def test_evaluate_rejects_duplicate_evidence_ids(dependencies):
    dependencies["provider"].generate.return_value = (
        '{"claims": [{"claim": "Applicants must be aged 21–60.", '
        '"verdict": "SUPPORTED", '
        '"evidence_source_ids": ["[S1]", "[S1]"], '
        '"explanation": "The evidence supports the claim."}]}'
    )

    with pytest.raises(RuntimeError, match="duplicate evidence IDs"):
        await dependencies["evaluator"].evaluate(
            query="What is the eligible age range?",
            answer="Applicants must be aged 21–60.",
            results=[dependencies["result"]],
        )


@pytest.mark.asyncio
async def test_evaluate_rejects_empty_query(dependencies):
    with pytest.raises(ValueError, match="query cannot be empty"):
        await dependencies["evaluator"].evaluate(
            query="   ",
            answer="Some answer.",
            results=[dependencies["result"]],
        )

    dependencies["provider"].generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_evaluate_rejects_empty_answer(dependencies):
    with pytest.raises(ValueError, match="answer cannot be empty"):
        await dependencies["evaluator"].evaluate(
            query="What is RAG?",
            answer="   ",
            results=[dependencies["result"]],
        )

    dependencies["provider"].generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_evaluate_accepts_empty_claim_list(dependencies):
    dependencies["provider"].generate.return_value = '{"claims": []}'

    result = await dependencies["evaluator"].evaluate(
        query="What is RAG?",
        answer="I cannot provide an answer.",
        results=[dependencies["result"]],
    )

    assert result.claims == []
    assert result.overall_verdict == "INSUFFICIENT"
    assert result.is_grounded is False


@pytest.mark.asyncio
@pytest.mark.parametrize("template", ["```json\n{}\n```", "```\n{}\n```", "\n ```JSON\n{}\n``` \n"])
async def test_evaluate_accepts_fenced_json(dependencies, template):
    payload = dependencies["provider"].generate.return_value
    dependencies["provider"].generate.return_value = template.replace("{}", payload)

    result = await dependencies["evaluator"].evaluate(
        "Age?", "21-60 [S1]", [dependencies["result"]]
    )

    assert result.is_grounded is True


@pytest.mark.asyncio
@pytest.mark.parametrize("source_id", ["S1", "s1", " [S1] ", "[ s1 ]"])
async def test_evaluate_normalizes_source_ids(dependencies, source_id):
    payload = dependencies["provider"].generate.return_value
    dependencies["provider"].generate.return_value = payload.replace("[S1]", source_id)

    result = await dependencies["evaluator"].evaluate(
        "Age?", "21-60 [S1]", [dependencies["result"]]
    )

    assert result.claims[0].evidence_source_ids == ["[S1]"]


@pytest.mark.asyncio
@pytest.mark.parametrize("source_id", ["S9", "[S1", "S1]", "Source 1", "S1, S2", "1"])
async def test_evaluate_still_rejects_unrecognized_source_ids(dependencies, source_id):
    payload = dependencies["provider"].generate.return_value
    dependencies["provider"].generate.return_value = payload.replace("[S1]", source_id)

    with pytest.raises(RuntimeError, match="unknown evidence IDs"):
        await dependencies["evaluator"].evaluate("Age?", "21-60 [S1]", [dependencies["result"]])


@pytest.mark.asyncio
async def test_evaluate_rejects_ids_that_are_duplicates_once_normalized(dependencies):
    payload = dependencies["provider"].generate.return_value
    dependencies["provider"].generate.return_value = payload.replace('"[S1]"', '"S1", "[S1]"')

    with pytest.raises(RuntimeError, match="duplicate evidence IDs"):
        await dependencies["evaluator"].evaluate("Age?", "21-60 [S1]", [dependencies["result"]])


@pytest.mark.asyncio
@pytest.mark.parametrize("group", ["[S1, S2]", "[S1,S2]", "[ s1 , s2 ]"])
async def test_evaluate_expands_grouped_source_ids(dependencies, group):
    payload = dependencies["provider"].generate.return_value
    dependencies["provider"].generate.return_value = payload.replace("[S1]", group)

    result = await dependencies["evaluator"].evaluate(
        "Age?", "21-60 [S1, S2]", [dependencies["result"]] * 2
    )

    assert result.claims[0].evidence_source_ids == ["[S1]", "[S2]"]


@pytest.mark.asyncio
@pytest.mark.parametrize("group", ["[S1, S999]", "[S1, ]", "[S1, page 2]", "[S1, S2"])
async def test_evaluate_rejects_groups_with_unknown_source_ids(dependencies, group):
    payload = dependencies["provider"].generate.return_value
    dependencies["provider"].generate.return_value = payload.replace("[S1]", group)

    with pytest.raises(RuntimeError, match="unknown evidence IDs"):
        await dependencies["evaluator"].evaluate("Age?", "21-60 [S1]", [dependencies["result"]] * 2)
