from typing import Any

import anthropic
from anthropic import AsyncAnthropic
from anthropic.types.beta import BetaMessageParam

from rag_engine.core.config import get_settings
from rag_engine.generation.providers.base import (
    LLMProvider,
    LLMProviderError,
    LLMResponseError,
    LLMTimeoutError,
)
from rag_engine.schemas.generation import ChatMessage

FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Any other stop reason, such as max_tokens or refusal, means the answer is not complete.
COMPLETE_STOP_REASONS = frozenset({"end_turn", "stop_sequence"})


class AnthropicProvider(LLMProvider):
    """Generate responses using Anthropic's Claude Messages API."""

    def __init__(self, client: AsyncAnthropic | None = None) -> None:
        """Create a provider from the settings, or around an existing client."""
        settings = get_settings()

        self.model = settings.llm_model
        self.max_tokens = settings.llm_max_tokens
        self.refusal_fallback = settings.llm_refusal_fallback

        if client is not None:
            self.client = client
            return

        if settings.llm_api_key is None:
            raise ValueError("RAG_LLM_API_KEY must be configured")

        self.client = AsyncAnthropic(
            api_key=settings.llm_api_key.get_secret_value(),
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    async def generate(
        self,
        messages: list[ChatMessage],
    ) -> str:
        """Generate a complete text response from Claude."""
        if not messages:
            raise ValueError("messages cannot be empty")

        system_messages = [message.content for message in messages if message.role == "system"]

        user_messages: list[BetaMessageParam] = [
            {
                "role": "user",
                "content": message.content,
            }
            for message in messages
            if message.role == "user"
        ]

        if not user_messages:
            raise ValueError("at least one user message is required")

        options: dict[str, Any] = {}

        if self.refusal_fallback:
            # "default" lets the API pick the fallback model. On a model without fallback
            # support, the request runs on the configured model alone.
            options = {"betas": [FALLBACK_BETA], "fallbacks": "default"}

        # The SDK retries transient failures itself. Its errors are translated, most
        # specific first, so callers can tell a timeout from other failures.
        try:
            response = await self.client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system="\n\n".join(system_messages),
                messages=user_messages,
                **options,
            )
        except (anthropic.APITimeoutError, anthropic.GatewayTimeoutError) as exc:
            raise LLMTimeoutError("The Anthropic API request timed out.") from exc
        except anthropic.APIStatusError as exc:
            raise LLMProviderError(
                f"The Anthropic API returned HTTP {exc.status_code} "
                f"(request ID: {exc.request_id or 'unknown'})."
            ) from exc
        except anthropic.APIConnectionError as exc:
            raise LLMProviderError("The Anthropic API could not be reached.") from exc

        if response.stop_reason not in COMPLETE_STOP_REASONS:
            raise LLMResponseError(
                f"Claude stopped before finishing its response (stop reason: "
                f"{response.stop_reason!r}, request ID: {response._request_id or 'unknown'})."
            )

        text_parts = [block.text for block in response.content if block.type == "text"]

        if not text_parts:
            raise LLMResponseError("Claude returned no text content")

        return "\n".join(text_parts).strip()

    async def aclose(self) -> None:
        """Close the underlying asynchronous HTTP client."""
        await self.client.close()
