from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or a .env file."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
    )

    app_name: str = "Advanced RAG Engine"
    # Production requires RAG_API_KEY and writes JSON logs.
    environment: Literal["development", "testing", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    chroma_persist_directory: Path = Path("data/chroma")
    chroma_collection_name: str = "knowledge_chunks"

    retrieval_top_k: int = Field(default=20, ge=1, le=100)
    rerank_top_k: int = Field(default=5, ge=1, le=50)
    # Reranked chunks scoring below this are not used as evidence. The default is tuned
    # for the default reranker model; set RAG_RERANK_MIN_SCORE to an empty value to disable.
    rerank_min_score: float | None = -6.0

    llm_provider: Literal["anthropic"] = "anthropic"
    llm_model: str = Field(default="claude-sonnet-5-5", min_length=1)
    llm_api_key: SecretStr | None = None
    # Thinking tokens count toward this limit, so a low value can cut answers off.
    llm_max_tokens: int = Field(default=16000, ge=1, le=128000)
    llm_timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    # Lets the API answer on a fallback model when the configured model declines.
    llm_refusal_fallback: bool = True

    # Clients send this in the X-API-Key header. Optional outside production.
    api_key: SecretStr | None = None
    # Requests allowed per client address in each window. 0 disables rate limiting.
    rate_limit_requests: int = Field(default=30, ge=0)
    rate_limit_window_seconds: float = Field(default=60.0, gt=0, le=86400)

    @field_validator("llm_api_key", "api_key", "rerank_min_score", mode="before")
    @classmethod
    def treat_blank_as_unset(cls, value: object) -> object:
        """Treat an empty value, such as RAG_API_KEY= in a .env file, as not configured."""
        if isinstance(value, str) and not value.strip():
            return None

        return value

    @model_validator(mode="after")
    def validate_rerank_limit(self) -> "Settings":
        if self.rerank_top_k > self.retrieval_top_k:
            raise ValueError("rerank_top_k cannot exceed retrieval_top_k")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached application settings instance."""
    return Settings()
