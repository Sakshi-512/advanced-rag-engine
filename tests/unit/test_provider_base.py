import pytest

from rag_engine.generation.providers.base import LLMProvider
from rag_engine.schemas.generation import ChatMessage


class FakeLLMProvider(LLMProvider):
    """Fake provider used to test the provider contract."""

    async def generate(
        self,
        messages: list[ChatMessage],
    ) -> str:
        return "Generated answer"


def test_provider_implementation_can_be_instantiated() -> None:
    provider = FakeLLMProvider()

    assert isinstance(provider, LLMProvider)


@pytest.mark.asyncio
async def test_provider_implementation_generates_response() -> None:
    provider = FakeLLMProvider()

    messages = [
        ChatMessage(role="system", content="Answer using evidence."),
        ChatMessage(role="user", content="What is RAG?"),
    ]

    response = await provider.generate(messages)

    assert response == "Generated answer"


def test_abstract_provider_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError, match="abstract"):
        LLMProvider()
