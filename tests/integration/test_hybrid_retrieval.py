import hashlib
from pathlib import Path

from rag_engine.core.config import Settings
from rag_engine.embeddings.service import EmbeddingService
from rag_engine.retrieval.bm25 import BM25Retriever
from rag_engine.retrieval.fusion import ReciprocalRankFusion
from rag_engine.retrieval.hybrid import HybridRetriever
from rag_engine.schemas.chunk import Chunk
from rag_engine.vectorstore.store import VectorStore


def create_chunk(content: str, index: int) -> Chunk:
    """Create a deterministic test chunk."""
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

    return Chunk(
        chunk_id=hashlib.sha256(f"chunk-{index}-{content_hash}".encode()).hexdigest(),
        document_id="a" * 64,
        content=content,
        source="loan_policy.txt",
        file_type="txt",
        page_number=None,
        chunk_index=index,
        start_char=0,
        end_char=len(content),
        content_hash=content_hash,
    )


def test_hybrid_retrieval_combines_dense_and_bm25_results(
    tmp_path: Path,
    monkeypatch,
) -> None:
    settings = Settings(
        _env_file=None,
        chroma_persist_directory=tmp_path,
        chroma_collection_name="hybrid_retrieval_test",
        retrieval_top_k=3,
        rerank_top_k=2,
    )

    monkeypatch.setattr(
        "rag_engine.vectorstore.store.get_settings",
        lambda: settings,
    )

    embedding_service = EmbeddingService()

    vector_store = VectorStore(
        embedding_service=embedding_service,
    )

    chunks = [
        create_chunk(
            "To verify a borrower's income, collect recent salary slips and bank statements.",
            0,
        ),
        create_chunk(
            "The property must undergo legal and technical valuation before loan approval.",
            1,
        ),
        create_chunk(
            "Borrowers must repay monthly loan instalments before the specified due date.",
            2,
        ),
    ]

    vector_store.add_chunks(chunks)

    bm25_retriever = BM25Retriever()

    hybrid_retriever = HybridRetriever(
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
        fusion=ReciprocalRankFusion(),
    )

    hybrid_retriever.refresh_index()

    results = hybrid_retriever.search(
        "Which documents are needed to verify a borrower's income?",
        top_k=3,
    )

    assert len(results) > 0
    assert results[0].chunk.chunk_id == chunks[0].chunk_id

    assert all(
        results[index].score >= results[index + 1].score for index in range(len(results) - 1)
    )
