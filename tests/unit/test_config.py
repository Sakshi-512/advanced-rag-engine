import pytest
from pydantic import ValidationError

from rag_engine.core.config import Settings, get_settings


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
