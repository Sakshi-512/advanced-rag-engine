from anthropic import AsyncAnthropic
from anthropic.types import MessageParam

from rag_engine.core.config import get_settings
from rag_engine.generation.providers.base import LLMProvider
from rag_engine.schemas.generation import ChatMessage


class AnthropicProvider(LLMProvider):
    """Generate responses using Anthropic's Claude Messages API."""

    DEFAULT_MODEL = "claude-sonnet-5-5"

    def __init__(self) -> None:
        settings = get_settings()

        if settings.llm_api_key is None:
            raise ValueError("RAG_LLM_API_KEY must be configured")

        self.model = settings.llm_model or self.DEFAULT_MODEL
        self.max_tokens = settings.llm_max_tokens

        self.client = AsyncAnthropic(
            api_key=settings.llm_api_key.get_secret_value(),
            timeout=settings.llm_timeout_seconds,
        )

    async def generate(
        self,
        messages: list[ChatMessage],
    ) -> str:
        """Generate a text response from Claude."""
        if not messages:
            raise ValueError("messages cannot be empty")

        system_messages = [message.content for message in messages if message.role == "system"]

        user_messages: list[MessageParam] = [
            {
                "role": "user",
                "content": message.content,
            }
            for message in messages
            if message.role == "user"
        ]

        if not user_messages:
            raise ValueError("at least one user message is required")

        response = await self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system="\n\n".join(system_messages),
            messages=user_messages,
        )

        text_parts = [block.text for block in response.content if block.type == "text"]

        if not text_parts:
            raise RuntimeError("Claude returned no text content")

        return "\n".join(text_parts).strip()

    async def aclose(self) -> None:
        """Close the underlying asynchronous HTTP client."""
        await self.client.close()
