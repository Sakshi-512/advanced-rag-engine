import asyncio

from rag_engine.generation.providers.anthropic import AnthropicProvider
from rag_engine.schemas.generation import ChatMessage


async def main() -> None:
    """Verify connectivity with the configured Claude model."""
    provider = AnthropicProvider()

    messages = [
        ChatMessage(
            role="system",
            content="Answer clearly and concisely.",
        ),
        ChatMessage(
            role="user",
            content=(
                "In exactly two sentences, explain what Retrieval-Augmented Generation (RAG) is."
            ),
        ),
    ]

    print(f"Sending request to Claude model: {provider.model}")

    response = await provider.generate(messages)

    print("\nClaude response:")
    print(response)

    print("\nAnthropic API connection successful.")


if __name__ == "__main__":
    asyncio.run(main())
