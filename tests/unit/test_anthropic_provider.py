from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from rag_engine.core.config import Settings
from rag_engine.generation.providers.anthropic import AnthropicProvider
from rag_engine.schemas.generation import ChatMessage


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> AnthropicProvider:
    settings = Settings(
        _env_file=None,
        llm_provider="anthropic",
        llm_model="claude-sonnet-5-5",
        llm_api_key="test-api-key",
        llm_max_tokens=2048,
        llm_timeout_seconds=60.0,
    )

    fake_response = SimpleNamespace(
        content=[
            SimpleNamespace(type="text", text="The answer is based on evidence."),
        ],
    )

    fake_client = MagicMock()
    fake_client.messages.create = AsyncMock(return_value=fake_response)

    monkeypatch.setattr(
        "rag_engine.generation.providers.anthropic.get_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        "rag_engine.generation.providers.anthropic.AsyncAnthropic",
        lambda **kwargs: fake_client,
    )

    return AnthropicProvider()


@pytest.mark.asyncio
async def test_generate_returns_claude_response(
    provider: AnthropicProvider,
) -> None:
    messages = [
        ChatMessage(role="system", content="Answer using evidence."),
        ChatMessage(role="user", content="What is RAG?"),
    ]

    response = await provider.generate(messages)

    assert response == "The answer is based on evidence."


@pytest.mark.asyncio
async def test_generate_sends_system_and_user_messages_separately(
    provider: AnthropicProvider,
) -> None:
    messages = [
        ChatMessage(role="system", content="Follow these rules."),
        ChatMessage(role="user", content="Question one."),
        ChatMessage(role="user", content="Question two."),
    ]

    await provider.generate(messages)

    provider.client.messages.create.assert_awaited_once_with(
        model="claude-sonnet-5-5",
        max_tokens=2048,
        system="Follow these rules.",
        messages=[
            {"role": "user", "content": "Question one."},
            {"role": "user", "content": "Question two."},
        ],
    )


@pytest.mark.asyncio
async def test_generate_rejects_empty_messages(
    provider: AnthropicProvider,
) -> None:
    with pytest.raises(ValueError, match="messages cannot be empty"):
        await provider.generate([])


@pytest.mark.asyncio
async def test_generate_requires_user_message(
    provider: AnthropicProvider,
) -> None:
    messages = [
        ChatMessage(role="system", content="Follow these rules."),
    ]

    with pytest.raises(ValueError, match="at least one user message"):
        await provider.generate(messages)


@pytest.mark.asyncio
async def test_generate_rejects_response_without_text(
    provider: AnthropicProvider,
) -> None:
    provider.client.messages.create.return_value = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking"),
        ],
    )

    messages = [
        ChatMessage(role="user", content="What is RAG?"),
    ]

    with pytest.raises(RuntimeError, match="no text content"):
        await provider.generate(messages)


def test_provider_requires_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="anthropic",
        llm_api_key=None,
    )

    monkeypatch.setattr(
        "rag_engine.generation.providers.anthropic.get_settings",
        lambda: settings,
    )

    with pytest.raises(ValueError, match="RAG_LLM_API_KEY"):
        AnthropicProvider()
