import hashlib
from pathlib import Path

from rag_engine.core.config import Settings
from rag_engine.embeddings.service import EmbeddingService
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


def test_real_embedding_model_retrieves_relevant_chunks(
    tmp_path: Path,
    monkeypatch,
) -> None:
    settings = Settings(
        _env_file=None,
        chroma_persist_directory=tmp_path,
        chroma_collection_name="dense_retrieval_test",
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
            "The property must undergo a legal and technical valuation before loan approval.",
            1,
        ),
        create_chunk(
            "Borrowers must repay their monthly loan instalments before the specified due date.",
            2,
        ),
    ]

    vector_store.add_chunks(chunks)

    results = vector_store.search("Which documents are needed to verify a borrower's income?")

    assert len(results) == 3
    assert results[0].chunk.content == chunks[0].content

    assert all(
        results[index].distance <= results[index + 1].distance for index in range(len(results) - 1)
    )
