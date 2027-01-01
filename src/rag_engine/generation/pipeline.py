import asyncio
import logging
import re

from rag_engine.evaluation.base import GroundingEvaluationError, GroundingEvaluator
from rag_engine.generation.citations import CitationValidator
from rag_engine.generation.prompt import PromptBuilder
from rag_engine.generation.providers.base import LLMProvider, LLMResponseError
from rag_engine.retrieval.pipeline import RetrievalPipeline
from rag_engine.schemas.generation import GenerationResult

logger = logging.getLogger(__name__)


class GenerationPipeline:
    """Orchestrate retrieval, generation, and response evaluation."""

    ABSTENTION_MESSAGE = (
        "The available documents do not contain enough information to answer this question."
    )

    ANSWERABLE_STATUS = "STATUS: ANSWERABLE"
    ABSTAIN_STATUS = "STATUS: ABSTAIN"

    _MARKDOWN_CHARACTERS = re.compile(r"[*_`#>]")
    _STATUS_PATTERN = re.compile(r"status\s*:\s*(answerable|abstain)\s*[.!]?", re.IGNORECASE)

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        prompt_builder: PromptBuilder,
        llm_provider: LLMProvider,
        citation_validator: CitationValidator,
        grounding_evaluator: GroundingEvaluator,
    ) -> None:
        self.retrieval_pipeline = retrieval_pipeline
        self.prompt_builder = prompt_builder
        self.llm_provider = llm_provider
        self.citation_validator = citation_validator
        self.grounding_evaluator = grounding_evaluator

    @classmethod
    def _parse_status(cls, line: str) -> str | None:
        """Return the canonical status when a line contains nothing but a status."""
        plain_line = cls._MARKDOWN_CHARACTERS.sub("", line).strip()
        match = cls._STATUS_PATTERN.fullmatch(plain_line)

        if match is None:
            return None

        return f"STATUS: {match.group(1).upper()}"

    @classmethod
    def _parse_response(cls, response: str) -> tuple[str, bool]:
        """Extract the model's status and answer from its response."""
        status_line, _, answer = response.strip().partition("\n")

        status = cls._parse_status(status_line)

        if status is None:
            raise LLMResponseError(
                f"Claude returned an unrecognized response status: {status_line.strip()!r}"
            )

        if any(cls._parse_status(line) not in (None, status) for line in answer.splitlines()):
            raise LLMResponseError("Claude returned conflicting response statuses.")

        answer = answer.strip()
        abstained = status == cls.ABSTAIN_STATUS

        if not answer:
            if not abstained:
                raise LLMResponseError("Claude returned an invalid response format.")

            answer = cls.ABSTENTION_MESSAGE

        return answer, abstained

    async def generate(self, query: str) -> GenerationResult:
        """Generate an answer, validate citations, and evaluate claim grounding."""
        if not query.strip():
            raise ValueError("query cannot be empty or whitespace-only")

        retrieved_results = await asyncio.to_thread(
            self.retrieval_pipeline.search,
            query,
        )

        if not retrieved_results:
            answer = self.ABSTENTION_MESSAGE

            citation_validation = self.citation_validator.validate(
                answer=answer,
                results=[],
                abstained=True,
            )

            return GenerationResult(
                answer=answer,
                citation_validation=citation_validation,
                abstained=True,
            )

        messages = self.prompt_builder.build(
            query=query,
            results=retrieved_results,
        )

        response = await self.llm_provider.generate(messages)

        answer, abstained = self._parse_response(response)

        citation_validation = self.citation_validator.validate(
            answer=answer,
            results=retrieved_results,
            abstained=abstained,
        )

        grounding_evaluation = None

        if not abstained:
            try:
                grounding_evaluation = await self.grounding_evaluator.evaluate(
                    query=query,
                    answer=answer,
                    results=retrieved_results,
                )
            except GroundingEvaluationError:
                # Keep the answer. Without an evaluation, the result reports its
                # verification status as UNAVAILABLE and is never marked verified.
                logger.warning("Grounding evaluation failed; answer is unverified", exc_info=True)

        return GenerationResult(
            answer=answer,
            citation_validation=citation_validation,
            abstained=abstained,
            grounding_evaluation=grounding_evaluation,
        )
