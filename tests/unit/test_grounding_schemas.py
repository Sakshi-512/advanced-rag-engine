import pytest
from pydantic import ValidationError

from rag_engine.schemas.grounding import (
    ClaimEvaluation,
    GroundingEvaluationResult,
)


def create_claim(
    verdict: str,
    claim: str = "Personal loans are available to applicants aged 21–60.",
) -> ClaimEvaluation:
    return ClaimEvaluation(
        claim=claim,
        verdict=verdict,
        evidence_source_ids=["[S1]"],
        explanation="The retrieved evidence supports this assessment.",
    )


def test_all_supported_claims_are_grounded():
    result = GroundingEvaluationResult(
        claims=[
            create_claim("SUPPORTED"),
            create_claim("SUPPORTED", "The application requires identity verification."),
        ]
    )

    assert result.overall_verdict == "SUPPORTED"
    assert result.is_grounded is True


def test_contradicted_claim_makes_result_not_grounded():
    result = GroundingEvaluationResult(
        claims=[
            create_claim("SUPPORTED"),
            create_claim("CONTRADICTED"),
        ]
    )

    assert result.overall_verdict == "CONTRADICTED"
    assert result.is_grounded is False


def test_insufficient_claim_makes_result_inconclusive():
    result = GroundingEvaluationResult(
        claims=[
            create_claim("SUPPORTED"),
            create_claim("INSUFFICIENT"),
        ]
    )

    assert result.overall_verdict == "INSUFFICIENT"
    assert result.is_grounded is False


def test_contradiction_takes_precedence_over_insufficient_evidence():
    result = GroundingEvaluationResult(
        claims=[
            create_claim("INSUFFICIENT"),
            create_claim("CONTRADICTED"),
        ]
    )

    assert result.overall_verdict == "CONTRADICTED"
    assert result.is_grounded is False


def test_empty_claim_list_is_inconclusive():
    result = GroundingEvaluationResult(claims=[])

    assert result.overall_verdict == "INSUFFICIENT"
    assert result.is_grounded is False


def test_invalid_verdict_is_rejected():
    with pytest.raises(ValidationError):
        create_claim("MAYBE")


def test_empty_claim_text_is_rejected():
    with pytest.raises(ValidationError):
        create_claim("SUPPORTED", "")


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        ClaimEvaluation(
            claim="Test claim",
            verdict="SUPPORTED",
            evidence_source_ids=["[S1]"],
            explanation="Evidence supports the claim.",
            confidence=0.99,
        )
