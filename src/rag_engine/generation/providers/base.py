from abc import ABC, abstractmethod

from rag_engine.schemas.generation import ChatMessage


class LLMProvider(ABC):
    """Abstract interface for all LLM providers."""

    @abstractmethod
    async def generate(
        self,
        messages: list[ChatMessage],
    ) -> str:
        """Generate a response from a list of chat messages."""
        raise NotImplementedError
