import re

from rag_engine.schemas.generation import CitationValidationResult
from rag_engine.schemas.retrieval import RerankedResult


class CitationValidator:
    """Validate generated citation identifiers against retrieved evidence."""

    CITATION_PATTERN = re.compile(r"\[S(\d+)\]")

    def validate(
        self,
        answer: str,
        results: list[RerankedResult],
        abstained: bool = False,
    ) -> CitationValidationResult:
        """Validate citation references and enforce citations on answers."""
        if not answer.strip():
            raise ValueError("answer cannot be empty or whitespace-only")

        found_citations = list(
            dict.fromkeys(f"[S{match}]" for match in self.CITATION_PATTERN.findall(answer))
        )

        valid_source_ids = {f"[S{index}]" for index in range(1, len(results) + 1)}

        invalid_citations = [
            citation for citation in found_citations if citation not in valid_source_ids
        ]

        missing_citations = not abstained and not found_citations

        is_valid = not invalid_citations and not missing_citations

        return CitationValidationResult(
            is_valid=is_valid,
            found_citations=found_citations,
            invalid_citations=invalid_citations,
            missing_citations=missing_citations,
        )
