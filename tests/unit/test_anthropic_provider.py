import httpx2
import pytest
from fake_claude import TEST_API_KEY, FakeClaude, message

from rag_engine.core.config import Settings
from rag_engine.generation.providers.anthropic import FALLBACK_BETA, AnthropicProvider
from rag_engine.generation.providers.base import (
    LLMProviderError,
    LLMResponseError,
    LLMTimeoutError,
)
from rag_engine.schemas.generation import ChatMessage

QUESTION = [ChatMessage(role="user", content="What is RAG?")]


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    configured = Settings(
        llm_model="claude-sonnet-5-5",
        llm_api_key="test-api-key",
        llm_max_tokens=2048,
        llm_timeout_seconds=60.0,
    )
    monkeypatch.setattr(
        "rag_engine.generation.providers.anthropic.get_settings",
        lambda: configured,
    )
    return configured


async def generate(claude: FakeClaude, messages: list[ChatMessage] = QUESTION) -> str:
    return await claude.provider().generate(messages)


@pytest.mark.asyncio
async def test_generate_returns_claude_response(settings: Settings) -> None:
    response = await generate(
        FakeClaude("The answer is based on evidence."),
        [
            ChatMessage(role="system", content="Answer using evidence."),
            ChatMessage(role="user", content="What is RAG?"),
        ],
    )

    assert response == "The answer is based on evidence."


@pytest.mark.asyncio
async def test_generate_sends_system_and_user_messages_separately(settings: Settings) -> None:
    claude = FakeClaude("Answer.")

    await generate(
        claude,
        [
            ChatMessage(role="system", content="Follow these rules."),
            ChatMessage(role="user", content="Question one."),
            ChatMessage(role="user", content="Question two."),
        ],
    )

    body = claude.bodies()[0]
    assert body["model"] == "claude-sonnet-5-5"
    assert body["max_tokens"] == 2048
    assert body["system"] == "Follow these rules."
    assert body["messages"] == [
        {"role": "user", "content": "Question one."},
        {"role": "user", "content": "Question two."},
    ]


@pytest.mark.asyncio
async def test_refusal_fallback_is_requested_by_default(settings: Settings) -> None:
    claude = FakeClaude("Answer.")

    await generate(claude)

    assert claude.bodies()[0]["fallbacks"] == "default"
    assert FALLBACK_BETA in claude.requests[0].headers["anthropic-beta"]


@pytest.mark.asyncio
async def test_refusal_fallback_can_be_disabled(settings: Settings) -> None:
    settings.llm_refusal_fallback = False
    claude = FakeClaude("Answer.")

    await generate(claude)

    assert "fallbacks" not in claude.bodies()[0]
    assert "anthropic-beta" not in claude.requests[0].headers


@pytest.mark.asyncio
async def test_text_blocks_are_joined_and_other_blocks_ignored(settings: Settings) -> None:
    reply = message(
        content=[
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "First part."},
            {"type": "text", "text": "Second part."},
        ]
    )

    assert await generate(FakeClaude(reply)) == "First part.\nSecond part."


@pytest.mark.asyncio
async def test_generate_rejects_empty_messages(settings: Settings) -> None:
    with pytest.raises(ValueError, match="messages cannot be empty"):
        await generate(FakeClaude(), [])


@pytest.mark.asyncio
async def test_generate_requires_user_message(settings: Settings) -> None:
    with pytest.raises(ValueError, match="at least one user message"):
        await generate(FakeClaude(), [ChatMessage(role="system", content="Follow these rules.")])


@pytest.mark.asyncio
async def test_generate_rejects_response_without_text(settings: Settings) -> None:
    reply = message(content=[{"type": "thinking", "thinking": "", "signature": "sig"}])

    with pytest.raises(LLMResponseError, match="no text content"):
        await generate(FakeClaude(reply))


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal", "pause_turn", "tool_use"])
async def test_incomplete_responses_are_rejected(settings: Settings, stop_reason: str) -> None:
    """A cut-off answer can look complete, so it must never be returned."""
    reply = message("The minimum age is", stop_reason=stop_reason)

    with pytest.raises(LLMResponseError, match=stop_reason) as raised:
        await generate(FakeClaude(reply))

    assert "req_test_123" in str(raised.value)


@pytest.mark.asyncio
async def test_stop_sequence_is_a_complete_response(settings: Settings) -> None:
    reply = message("Done.", stop_reason="stop_sequence")

    assert await generate(FakeClaude(reply)) == "Done."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [httpx2.ReadTimeout("read timed out"), httpx2.ConnectTimeout("connect timed out"), 504],
)
async def test_timeouts_raise_llm_timeout_error(settings: Settings, reply: Exception | int) -> None:
    with pytest.raises(LLMTimeoutError):
        await generate(FakeClaude(reply))


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 429, 500, 529])
async def test_status_errors_raise_provider_error_with_status(
    settings: Settings, status: int
) -> None:
    with pytest.raises(LLMProviderError) as raised:
        await generate(FakeClaude(status))

    assert not isinstance(raised.value, LLMTimeoutError)
    assert f"HTTP {status}" in str(raised.value)
    assert "req_test_123" in str(raised.value)
    assert TEST_API_KEY not in str(raised.value)


@pytest.mark.asyncio
async def test_connection_error_is_not_reported_as_timeout(settings: Settings) -> None:
    with pytest.raises(LLMProviderError, match="could not be reached") as raised:
        await generate(FakeClaude(httpx2.ConnectError("connection refused")))

    assert not isinstance(raised.value, LLMTimeoutError)


def test_provider_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(llm_api_key=None)

    monkeypatch.setattr(
        "rag_engine.generation.providers.anthropic.get_settings",
        lambda: settings,
    )

    with pytest.raises(ValueError, match="RAG_LLM_API_KEY"):
        AnthropicProvider()


def test_client_uses_configured_timeout_and_retries(settings: Settings) -> None:
    settings.llm_timeout_seconds = 12.5
    settings.llm_max_retries = 4

    provider = AnthropicProvider()

    assert provider.client.timeout == 12.5
    assert provider.client.max_retries == 4
