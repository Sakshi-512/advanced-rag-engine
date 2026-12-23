import hashlib

import pytest

from rag_engine.generation.prompt import PromptBuilder
from rag_engine.schemas.chunk import Chunk
from rag_engine.schemas.retrieval import RerankedResult


def create_result(
    content: str,
    index: int,
    source: str = "loan_policy.pdf",
    page_number: int | None = 1,
) -> RerankedResult:
    """Create a deterministic reranked result."""
    content_hash = hashlib.sha256(content.encode()).hexdigest()
    document_id = hashlib.sha256(b"prompt-test").hexdigest()

    return RerankedResult(
        chunk=Chunk(
            chunk_id=hashlib.sha256(f"{document_id}:{index}:{content_hash}".encode()).hexdigest(),
            document_id=document_id,
            content=content,
            source=source,
            file_type="pdf",
            page_number=page_number,
            chunk_index=index,
            start_char=0,
            end_char=len(content),
            content_hash=content_hash,
        ),
        score=0.9 - (index * 0.1),
    )


@pytest.fixture
def builder() -> PromptBuilder:
    return PromptBuilder()


def test_build_returns_system_and_user_messages(
    builder: PromptBuilder,
) -> None:
    messages = builder.build("What documents are required?", [])

    assert len(messages) == 2
    assert messages[0].role == "system"
    assert messages[1].role == "user"


def test_prompt_includes_question_and_evidence(
    builder: PromptBuilder,
) -> None:
    result = create_result(
        "Collect recent salary slips and bank statements.",
        0,
    )

    messages = builder.build(
        "How is income verified?",
        [result],
    )

    assert "How is income verified?" in messages[1].content
    assert "salary slips and bank statements" in messages[1].content
    assert "[S1]" in messages[1].content
    assert "loan_policy.pdf" in messages[1].content


def test_prompt_assigns_distinct_source_identifiers(
    builder: PromptBuilder,
) -> None:
    results = [
        create_result("Income verification policy.", 0),
        create_result("Property valuation policy.", 1),
    ]

    messages = builder.build("Explain the policies.", results)

    assert "[S1]" in messages[1].content
    assert "[S2]" in messages[1].content


def test_prompt_handles_missing_page_number(
    builder: PromptBuilder,
) -> None:
    result = create_result(
        "Repayment information.",
        0,
        page_number=None,
    )

    messages = builder.build("How does repayment work?", [result])

    assert "Page: Not available" in messages[1].content


def test_prompt_handles_no_retrieved_evidence(
    builder: PromptBuilder,
) -> None:
    messages = builder.build("What is the policy?", [])

    assert "No relevant evidence was retrieved." in messages[1].content
    assert "insufficient" in messages[0].content.lower()


@pytest.mark.parametrize("query", ["", " ", "\n", "\t"])
def test_prompt_rejects_empty_query(
    builder: PromptBuilder,
    query: str,
) -> None:
    with pytest.raises(ValueError, match="query cannot be empty"):
        builder.build(query, [])
