from typing import Literal

from pydantic import BaseModel, ConfigDict, computed_field

from rag_engine.schemas.grounding import GroundingEvaluationResult

VerificationStatus = Literal[
    "VERIFIED",
    "FAILED",
    "UNAVAILABLE",
    "NOT_APPLICABLE",
]


class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["system", "user"]
    content: str


class CitationValidationResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    is_valid: bool
    found_citations: list[str]
    invalid_citations: list[str]
    missing_citations: bool = False


class GenerationResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    answer: str
    citation_validation: CitationValidationResult
    abstained: bool
    grounding_evaluation: GroundingEvaluationResult | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def verification_status(self) -> VerificationStatus:
        """Describe whether the answer was verified, separately from its generation.

        VERIFIED: citations are valid and every claim is supported.
        FAILED: citations are invalid, or a claim is contradicted or unsupported.
        UNAVAILABLE: the grounding check could not be completed.
        NOT_APPLICABLE: the system abstained, so there is no answer to verify.
        """
        if self.abstained:
            return "NOT_APPLICABLE"

        if not self.citation_validation.is_valid:
            return "FAILED"

        if self.grounding_evaluation is None:
            return "UNAVAILABLE"

        return "VERIFIED" if self.grounding_evaluation.is_grounded else "FAILED"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_verified(self) -> bool:
        """Return whether the answer passed citation and grounding checks."""
        return self.verification_status == "VERIFIED"
