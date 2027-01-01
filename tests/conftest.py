from collections.abc import Iterator

import pytest

from rag_engine.core.config import Settings, get_settings

# Tests must never read the developer's .env file, which may hold real credentials.
Settings.model_config["env_file"] = None


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give every test default settings, unaffected by RAG_* variables in the shell."""
    import os

    for name in list(os.environ):
        if name.upper().startswith("RAG_") or name.upper().startswith("ANTHROPIC_"):
            monkeypatch.delenv(name)

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
