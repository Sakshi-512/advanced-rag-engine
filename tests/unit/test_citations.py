import hashlib

import pytest

from rag_engine.generation.citations import CitationValidator
from rag_engine.schemas.chunk import Chunk
from rag_engine.schemas.retrieval import RerankedResult


def create_result(content: str, index: int) -> RerankedResult:
    """Create a deterministic reranked result."""
    content_hash = hashlib.sha256(content.encode()).hexdigest()
    document_id = hashlib.sha256(b"citation-test").hexdigest()

    chunk_id = hashlib.sha256(f"{document_id}:{index}:{content_hash}".encode()).hexdigest()

    return RerankedResult(
        chunk=Chunk(
            chunk_id=chunk_id,
            document_id=document_id,
            content=content,
            source="loan_policy.pdf",
            file_type="pdf",
            page_number=index + 1,
            chunk_index=index,
            start_char=0,
            end_char=len(content),
            content_hash=content_hash,
        ),
        score=0.9,
    )


@pytest.fixture
def validator() -> CitationValidator:
    return CitationValidator()


@pytest.fixture
def results() -> list[RerankedResult]:
    return [
        create_result("Income verification requirements.", 0),
        create_result("Property valuation requirements.", 1),
        create_result("Loan repayment requirements.", 2),
    ]


def test_accepts_valid_citations(
    validator: CitationValidator,
    results: list[RerankedResult],
) -> None:
    validation = validator.validate(
        "Income verification is required [S1]. Property valuation is required [S2].",
        results,
    )

    assert validation.is_valid is True
    assert validation.found_citations == ["[S1]", "[S2]"]
    assert validation.invalid_citations == []
    assert validation.missing_citations is False


def test_rejects_unknown_citations(
    validator: CitationValidator,
    results: list[RerankedResult],
) -> None:
    validation = validator.validate(
        "The policy requires approval [S4].",
        results,
    )

    assert validation.is_valid is False
    assert validation.invalid_citations == ["[S4]"]


def test_identifies_valid_and_invalid_citations(
    validator: CitationValidator,
    results: list[RerankedResult],
) -> None:
    validation = validator.validate(
        "Income verification [S1] and repayment [S3] are required [S5].",
        results,
    )

    assert validation.is_valid is False
    assert validation.found_citations == ["[S1]", "[S3]", "[S5]"]
    assert validation.invalid_citations == ["[S5]"]


def test_removes_duplicate_citations(
    validator: CitationValidator,
    results: list[RerankedResult],
) -> None:
    validation = validator.validate(
        "Income verification [S1] is important. See also [S1].",
        results,
    )

    assert validation.found_citations == ["[S1]"]
    assert validation.is_valid is True


def test_rejects_answer_without_citations(
    validator: CitationValidator,
    results: list[RerankedResult],
) -> None:
    validation = validator.validate(
        "Income verification is required.",
        results,
    )

    assert validation.is_valid is False
    assert validation.found_citations == []
    assert validation.invalid_citations == []
    assert validation.missing_citations is True


def test_accepts_abstention_without_citations(
    validator: CitationValidator,
    results: list[RerankedResult],
) -> None:
    validation = validator.validate(
        "The available evidence does not provide enough information.",
        results,
        abstained=True,
    )

    assert validation.is_valid is True
    assert validation.found_citations == []
    assert validation.invalid_citations == []
    assert validation.missing_citations is False


def test_rejects_citations_when_no_evidence_exists(
    validator: CitationValidator,
) -> None:
    validation = validator.validate(
        "The answer is supported by the policy [S1].",
        [],
    )

    assert validation.is_valid is False
    assert validation.invalid_citations == ["[S1]"]


def test_rejects_unknown_citation_in_abstention(
    validator: CitationValidator,
    results: list[RerankedResult],
) -> None:
    validation = validator.validate(
        "The evidence is insufficient [S9].",
        results,
        abstained=True,
    )

    assert validation.is_valid is False
    assert validation.invalid_citations == ["[S9]"]


@pytest.mark.parametrize("answer", ["", " ", "\n", "\t"])
def test_rejects_empty_answers(
    validator: CitationValidator,
    results: list[RerankedResult],
    answer: str,
) -> None:
    with pytest.raises(ValueError, match="answer cannot be empty"):
        validator.validate(answer, results)


@pytest.mark.parametrize(
    ("answer", "found"),
    [
        ("Both apply [S1, S2].", ["[S1]", "[S2]"]),
        ("All apply [S3,S1,S2].", ["[S3]", "[S1]", "[S2]"]),
        ("Spaced [ S1 ,  S2 ].", ["[S1]", "[S2]"]),
        ("Wrapped [S1,\nS2].", ["[S1]", "[S2]"]),
        ("Mixed [S2] and [S1, S3].", ["[S2]", "[S1]", "[S3]"]),
        ("Adjacent [S1][S2, S3].", ["[S1]", "[S2]", "[S3]"]),
        ("Repeated [S1, S1] and [S2, S1].", ["[S1]", "[S2]"]),
    ],
)
def test_accepts_grouped_citations(
    validator: CitationValidator,
    results: list[RerankedResult],
    answer: str,
    found: list[str],
) -> None:
    validation = validator.validate(answer, results)

    assert validation.is_valid is True
    assert validation.found_citations == found
    assert validation.invalid_citations == []
    assert validation.missing_citations is False


@pytest.mark.parametrize(
    ("answer", "invalid"),
    [
        ("Partly known [S1, S999].", ["[S999]"]),
        ("Unknown first [S0, S1].", ["[S0]"]),
        ("Nothing known [S8, S9].", ["[S8]", "[S9]"]),
        ("Repeated [S9, S9] and [S1, S9].", ["[S9]"]),
        ("Good group [S1, S2], bad single [S7].", ["[S7]"]),
    ],
)
def test_flags_each_unknown_source_in_a_group(
    validator: CitationValidator,
    results: list[RerankedResult],
    answer: str,
    invalid: list[str],
) -> None:
    validation = validator.validate(answer, results)

    assert validation.is_valid is False
    assert validation.invalid_citations == invalid
    assert validation.missing_citations is False


@pytest.mark.parametrize(
    "malformed",
    [
        "[S1,, S2]",
        "[S1, ]",
        "[, S1]",
        "[S1 S2]",
        "[S1; S2]",
        "[S1-S3]",
        "[S1 and S2]",
        "[S1, 2]",
        "[S1, page 4]",
        "[S1, S2",
        "[S1",
    ],
)
def test_flags_malformed_citations_even_beside_valid_ones(
    validator: CitationValidator,
    results: list[RerankedResult],
    malformed: str,
) -> None:
    beside_valid = validator.validate(f"Income is verified [S3]. Rates vary {malformed}", results)

    assert beside_valid.is_valid is False
    assert beside_valid.found_citations == ["[S3]"]
    assert beside_valid.invalid_citations == [malformed]

    alone = validator.validate(f"Rates vary {malformed}", results)

    assert alone.is_valid is False
    assert alone.missing_citations is True


@pytest.mark.parametrize(
    "text", ["[S3 bucket]", "[1, 2]", "[see appendix, page 2]", "[Section 4]", "[]", "S1, S2"]
)
def test_ordinary_text_is_not_treated_as_a_citation(
    validator: CitationValidator,
    results: list[RerankedResult],
    text: str,
) -> None:
    validation = validator.validate(f"Income is verified [S1]. See {text}.", results)

    assert validation.is_valid is True
    assert validation.found_citations == ["[S1]"]
