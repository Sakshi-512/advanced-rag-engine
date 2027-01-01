import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

RelevanceScore = Annotated[int, Field(ge=0, le=3)]


class EvaluationSample(BaseModel):
    """Represent one query and its manually judged relevant chunks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str = Field(min_length=1)
    relevance: dict[str, RelevanceScore] = Field(min_length=1)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        """Reject queries containing only whitespace."""
        normalized = value.strip()

        if not normalized:
            raise ValueError("query cannot be empty or whitespace-only")

        return normalized

    @field_validator("relevance")
    @classmethod
    def validate_relevance(cls, value: dict[str, RelevanceScore]) -> dict[str, RelevanceScore]:
        """Validate chunk IDs and require at least one relevant chunk."""
        for chunk_id in value:
            if re.fullmatch(r"[a-f0-9]{64}", chunk_id) is None:
                raise ValueError(f"Invalid chunk ID: {chunk_id!r}")

        if not any(score > 0 for score in value.values()):
            raise ValueError("At least one chunk must have a positive relevance score")

        return value


class EvaluationDataset(BaseModel):
    """Represent a versioned collection of retrieval evaluation samples."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    samples: list[EvaluationSample] = Field(min_length=1)

    @field_validator("name", "version")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        """Reject metadata fields containing only whitespace."""
        normalized = value.strip()

        if not normalized:
            raise ValueError("value cannot be empty or whitespace-only")

        return normalized


class RetrievalBenchmarkResult(BaseModel):
    """Represent aggregated retrieval metrics for an evaluation dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_name: str
    dataset_version: str
    query_count: int = Field(gt=0)
    recall_at_k: dict[int, float]
    mean_reciprocal_rank: float = Field(ge=0.0, le=1.0)
    ndcg_at_k: dict[int, float]


class AbstentionDataset(BaseModel):
    """Questions that the indexed documents cannot answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    description: str = ""
    # Unrelated to the documents: retrieval should return no evidence at all.
    off_topic: list[str] = Field(min_length=1)
    # About the domain but not covered: left to the language model to decline.
    on_topic_unanswerable: list[str] = Field(default_factory=list)


class AbstentionBenchmarkResult(BaseModel):
    """How well a relevance cutoff separates answerable from unrelated questions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_score: float | None
    answerable_query_count: int = Field(ge=0)
    answerable_with_evidence_rate: float = Field(ge=0, le=1)
    relevant_chunks_kept_rate: float = Field(ge=0, le=1)
    off_topic_query_count: int = Field(ge=0)
    off_topic_rejected_rate: float = Field(ge=0, le=1)
    lowest_relevant_score: float | None
    highest_off_topic_score: float | None
