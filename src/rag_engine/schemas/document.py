from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Document(BaseModel):
    """A validated unit of extracted document content."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    document_id: str = Field(min_length=1)
    content: str = Field(min_length=1)
    source: str = Field(min_length=1)
    file_type: Literal["pdf", "txt", "md"]
    page_number: int | None = Field(default=None, ge=1)
    content_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
