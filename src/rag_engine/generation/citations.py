import re

from rag_engine.schemas.generation import CitationValidationResult
from rag_engine.schemas.retrieval import RerankedResult


class CitationValidator:
    """Validate generated citation identifiers against retrieved evidence."""

    # One or more comma-separated source IDs in brackets, such as [S1] or [S1, S2].
    CITATION_PATTERN = re.compile(r"\[\s*S\d+(?:\s*,\s*S\d+)*\s*\]")

    _SOURCE_ID_PATTERN = re.compile(r"\bS\d+\b")
    _BRACKET_PATTERN = re.compile(r"\[[^\[\]]*\]")
    _UNCLOSED_PATTERN = re.compile(r"\[\s*S\d+\b(?:\s*,\s*S\d+\b)*(?![^\[\]]*\])")
    _SEPARATORS_PATTERN = re.compile(r"(?:[\s,;&/+\-\u2013]|\band\b)*")

    @classmethod
    def _is_malformed_citation(cls, bracket: str) -> bool:
        """Return whether bracketed text is a broken citation rather than ordinary prose."""
        if cls.CITATION_PATTERN.fullmatch(bracket) or not cls._SOURCE_ID_PATTERN.search(bracket):
            return False

        # Text such as [S3 bucket] mentions no list of sources, so it is left alone.
        remainder = cls._SOURCE_ID_PATTERN.sub("", bracket[1:-1])
        is_list = "," in bracket or ";" in bracket
        return is_list or cls._SEPARATORS_PATTERN.fullmatch(remainder) is not None

    @classmethod
    def _find_malformed_citations(cls, answer: str) -> list[str]:
        """Return broken citations exactly as written in the answer."""
        malformed = [
            bracket
            for bracket in cls._BRACKET_PATTERN.findall(answer)
            if cls._is_malformed_citation(bracket)
        ]
        return list(dict.fromkeys(malformed + cls._UNCLOSED_PATTERN.findall(answer)))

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
            dict.fromkeys(
                f"[{source_id}]"
                for citation in self.CITATION_PATTERN.findall(answer)
                for source_id in self._SOURCE_ID_PATTERN.findall(citation)
            )
        )

        valid_source_ids = {f"[S{index}]" for index in range(1, len(results) + 1)}

        invalid_citations = [
            citation for citation in found_citations if citation not in valid_source_ids
        ] + self._find_malformed_citations(answer)

        missing_citations = not abstained and not found_citations

        is_valid = not invalid_citations and not missing_citations

        return CitationValidationResult(
            is_valid=is_valid,
            found_citations=found_citations,
            invalid_citations=invalid_citations,
            missing_citations=missing_citations,
        )
