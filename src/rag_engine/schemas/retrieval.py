from pydantic import BaseModel, ConfigDict, Field

from rag_engine.schemas.chunk import Chunk


class RetrievedChunk(BaseModel):
    """A document chunk retrieved through similarity search."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: Chunk
    distance: float = Field(ge=0.0, le=2.0)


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
