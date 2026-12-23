from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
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
    environment: Literal["development", "testing", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    chroma_persist_directory: Path = Path("data/chroma")
    chroma_collection_name: str = "knowledge_chunks"

    retrieval_top_k: int = Field(default=20, ge=1, le=100)
    rerank_top_k: int = Field(default=5, ge=1, le=50)

    llm_provider: Literal["openai", "anthropic", "gemini", "ollama"] | None = None
    llm_model: str | None = None
    llm_api_key: SecretStr | None = None
    llm_max_tokens: int = Field(default=2048, ge=1, le=128000)
    llm_timeout_seconds: float = Field(default=60.0, gt=0, le=600)

    @model_validator(mode="after")
    def validate_rerank_limit(self) -> "Settings":
        if self.rerank_top_k > self.retrieval_top_k:
            raise ValueError("rerank_top_k cannot exceed retrieval_top_k")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached application settings instance."""
    return Settings()
