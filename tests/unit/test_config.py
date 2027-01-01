from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_engine.core.config import Settings, get_settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_default_settings() -> None:
    settings = Settings(_env_file=None)

    assert settings.app_name == "Advanced RAG Engine"
    assert settings.environment == "development"
    assert settings.retrieval_top_k == 20
    assert settings.rerank_top_k == 5


def test_environment_variable_overrides_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_RETRIEVAL_TOP_K", "30")

    settings = Settings(_env_file=None)

    assert settings.retrieval_top_k == 30


def test_invalid_retrieval_limit_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, retrieval_top_k=0)


def test_rerank_limit_cannot_exceed_retrieval_limit() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            retrieval_top_k=10,
            rerank_top_k=20,
        )


def test_get_settings_returns_cached_instance() -> None:
    get_settings.cache_clear()

    first = get_settings()
    second = get_settings()

    assert first is second

    get_settings.cache_clear()


def test_example_env_file_works_for_local_development(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAG_CHROMA_PERSIST_DIRECTORY", raising=False)

    settings = Settings(_env_file=PROJECT_ROOT / ".env.example")

    assert not settings.chroma_persist_directory.is_absolute()


def test_docker_compose_still_overrides_the_example_index_path() -> None:
    compose = (PROJECT_ROOT / "compose.yaml").read_text(encoding="utf-8")

    assert "RAG_CHROMA_PERSIST_DIRECTORY: /app/data/chroma" in compose
    assert "chroma_data:/app/data/chroma" in compose


def test_relevance_cutoff_is_on_by_default_and_can_be_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert Settings(_env_file=None).rerank_min_score == -6.0

    monkeypatch.setenv("RAG_RERANK_MIN_SCORE", "")
    assert Settings(_env_file=None).rerank_min_score is None


@pytest.mark.parametrize("provider", ["openai", "gemini", "ollama", ""])
def test_unsupported_llm_providers_are_rejected(provider: str) -> None:
    with pytest.raises(ValidationError, match="llm_provider"):
        Settings(_env_file=None, llm_provider=provider)


def test_blank_keys_count_as_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_API_KEY", "  ")
    monkeypatch.setenv("RAG_LLM_API_KEY", "")

    settings = Settings(_env_file=None)

    assert settings.api_key is None
    assert settings.llm_api_key is None


def test_keys_are_hidden_when_settings_are_printed() -> None:
    settings = Settings(_env_file=None, api_key="client-secret", llm_api_key="llm-secret")

    assert "client-secret" not in repr(settings)
    assert "llm-secret" not in str(settings)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("log_level", "VERBOSE"),
        ("environment", "staging"),
        ("rate_limit_requests", -1),
        ("llm_max_retries", 11),
    ],
)
def test_invalid_operational_settings_are_rejected(name: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{name: value})


def test_example_env_file_has_no_placeholders_that_break_startup() -> None:
    settings = Settings(_env_file=PROJECT_ROOT / ".env.example")

    assert settings.environment == "development"
    assert settings.llm_model.startswith("claude-")
    assert settings.api_key is None


def test_docker_compose_requires_production_settings() -> None:
    compose = (PROJECT_ROOT / "compose.yaml").read_text(encoding="utf-8")

    assert "RAG_ENVIRONMENT: production" in compose
    assert "/ready" in compose
