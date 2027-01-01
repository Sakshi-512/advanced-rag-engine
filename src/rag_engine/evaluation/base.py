from abc import ABC, abstractmethod

from rag_engine.schemas.grounding import GroundingEvaluationResult
from rag_engine.schemas.retrieval import RerankedResult


class GroundingEvaluationError(RuntimeError):
    """Raised when an answer's grounding could not be evaluated."""


class GroundingEvaluator(ABC):
    """Abstract interface for evaluating answer grounding."""

    @abstractmethod
    async def evaluate(
        self,
        query: str,
        answer: str,
        results: list[RerankedResult],
    ) -> GroundingEvaluationResult:
        """Evaluate whether answer claims are supported by retrieved evidence.

        Raises GroundingEvaluationError when no trustworthy verdict can be produced.
        """
        raise NotImplementedError
