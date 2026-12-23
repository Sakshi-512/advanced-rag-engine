from rag_engine.reranking.service import RerankingService
from rag_engine.schemas.chunk import Chunk
from rag_engine.schemas.retrieval import FusedResult


def create_chunk(content: str, index: int) -> Chunk:
    """Create a deterministic test chunk."""
    import hashlib

    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    document_id = hashlib.sha256(b"reranking-integration-test").hexdigest()

    return Chunk(
        chunk_id=hashlib.sha256(f"{document_id}:{index}:{content_hash}".encode()).hexdigest(),
        document_id=document_id,
        content=content,
        source="loan_policy.txt",
        file_type="txt",
        page_number=None,
        chunk_index=index,
        start_char=0,
        end_char=len(content),
        content_hash=content_hash,
    )


def test_real_cross_encoder_reranks_relevant_chunks() -> None:
    reranker = RerankingService()

    query = "Which documents are required to verify a borrower's income?"

    candidates = [
        FusedResult(
            chunk=create_chunk(
                "The property must undergo legal and technical valuation.",
                0,
            ),
            score=0.03,
        ),
        FusedResult(
            chunk=create_chunk(
                "To verify a borrower's income, collect recent salary slips and bank statements.",
                1,
            ),
            score=0.02,
        ),
        FusedResult(
            chunk=create_chunk(
                "Borrowers must repay their monthly loan instalments "
                "before the specified due date.",
                2,
            ),
            score=0.01,
        ),
    ]

    results = reranker.rerank(query, candidates)

    assert len(results) == 3
    assert results[0].chunk.chunk_index == 1

    assert all(
        results[index].score >= results[index + 1].score for index in range(len(results) - 1)
    )
