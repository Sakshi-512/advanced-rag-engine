from abc import ABC, abstractmethod

from rag_engine.schemas.generation import ChatMessage


class LLMProviderError(RuntimeError):
    """The language model service could not produce a response."""


class LLMTimeoutError(LLMProviderError, TimeoutError):
    """The language model service did not respond in time."""


class LLMResponseError(LLMProviderError):
    """The language model responded, but the response is incomplete or unusable."""


class LLMProvider(ABC):
    """Abstract interface for all LLM providers.

    Implementations raise LLMProviderError, or a subclass, for every failure of the
    underlying service, so callers never depend on a specific SDK's exceptions.
    """

    @abstractmethod
    async def generate(
        self,
        messages: list[ChatMessage],
    ) -> str:
        """Generate a response from a list of chat messages."""
        raise NotImplementedError
