import asyncio

from rag_engine.evaluation.base import GroundingEvaluator
from rag_engine.generation.citations import CitationValidator
from rag_engine.generation.prompt import PromptBuilder
from rag_engine.generation.providers.base import LLMProvider
from rag_engine.retrieval.pipeline import RetrievalPipeline
from rag_engine.schemas.generation import GenerationResult


class GenerationPipeline:
    """Orchestrate retrieval, generation, and response evaluation."""

    ABSTENTION_MESSAGE = (
        "The available documents do not contain enough information to answer this question."
    )

    ANSWERABLE_STATUS = "STATUS: ANSWERABLE"
    ABSTAIN_STATUS = "STATUS: ABSTAIN"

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
    def _parse_response(cls, response: str) -> tuple[str, bool]:
        """Extract the model's status and answer from its response."""
        status_line, separator, answer = response.partition("\n")

        status = status_line.strip()

        if status not in {cls.ANSWERABLE_STATUS, cls.ABSTAIN_STATUS}:
            raise RuntimeError(f"Claude returned an unrecognized response status: {status!r}")

        answer = answer.strip()

        if not separator or not answer:
            raise RuntimeError("Claude returned an invalid response format.")

        return answer, status == cls.ABSTAIN_STATUS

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
            grounding_evaluation = await self.grounding_evaluator.evaluate(
                query=query,
                answer=answer,
                results=retrieved_results,
            )

        return GenerationResult(
            answer=answer,
            citation_validation=citation_validation,
            abstained=abstained,
            grounding_evaluation=grounding_evaluation,
        )
