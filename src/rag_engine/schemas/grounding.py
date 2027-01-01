from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field

GroundingVerdict = Literal[
    "SUPPORTED",
    "CONTRADICTED",
    "INSUFFICIENT",
]


class ClaimEvaluation(BaseModel):
    """Represent the grounding assessment of one answer claim."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim: str = Field(min_length=1)
    verdict: GroundingVerdict
    evidence_source_ids: list[str] = Field(default_factory=list)
    explanation: str = Field(min_length=1)


class GroundingEvaluationResult(BaseModel):
    """Represent claim-level grounding results for a generated answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claims: list[ClaimEvaluation]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def overall_verdict(self) -> GroundingVerdict:
        """Aggregate individual claim verdicts into one overall verdict."""
        if not self.claims:
            return "INSUFFICIENT"

        verdicts = {claim.verdict for claim in self.claims}

        if "CONTRADICTED" in verdicts:
            return "CONTRADICTED"

        if "INSUFFICIENT" in verdicts:
            return "INSUFFICIENT"

        return "SUPPORTED"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_grounded(self) -> bool:
        """Return whether every evaluated claim is supported."""
        return self.overall_verdict == "SUPPORTED"
