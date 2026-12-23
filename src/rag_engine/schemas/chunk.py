from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Chunk(BaseModel):
    """A validated piece of a source document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    document_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    content: str = Field(min_length=1)
    source: str = Field(min_length=1)
    file_type: Literal["pdf", "txt", "md"]
    page_number: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(ge=0)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=1)
    content_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
