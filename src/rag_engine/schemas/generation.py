from typing import Literal

from pydantic import BaseModel, ConfigDict

from rag_engine.schemas.grounding import GroundingEvaluationResult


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
