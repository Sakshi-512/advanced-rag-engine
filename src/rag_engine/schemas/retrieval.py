from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag_engine.schemas.chunk import Chunk

MAX_COSINE_DISTANCE = 2.0

# Float32 cosine distances can overshoot their exact bounds by around 1e-7.
DISTANCE_ROUNDING_TOLERANCE = 1e-5


class RetrievedChunk(BaseModel):
    """A document chunk retrieved through similarity search."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: Chunk
    distance: float = Field(ge=0.0, le=MAX_COSINE_DISTANCE)

    @field_validator("distance", mode="before")
    @classmethod
    def absorb_rounding_error(cls, value: object) -> object:
        """Snap distances that miss a bound by rounding error; leave others to validation."""
        if isinstance(value, float):
            if -DISTANCE_ROUNDING_TOLERANCE <= value < 0.0:
                return 0.0

            if MAX_COSINE_DISTANCE < value <= MAX_COSINE_DISTANCE + DISTANCE_ROUNDING_TOLERANCE:
                return MAX_COSINE_DISTANCE

        return value


class BM25Result(BaseModel):
    """A chunk retrieved through BM25 keyword search."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: Chunk
    score: float


class FusedResult(BaseModel):
    """A chunk ranked using multiple retrieval methods."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: Chunk
    score: float = Field(gt=0.0)


class RerankedResult(BaseModel):
    """A chunk ranked using cross-encoder relevance scoring."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: Chunk
    score: float
