import json
from pathlib import Path

from rag_engine.vectorstore.store import VectorStore


def main() -> None:
    """Export indexed chunks for preparing retrieval evaluation judgments."""
    output_path = Path("data/evaluation/chunks.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    vector_store = VectorStore()
    chunks = vector_store.get_all_chunks()

    if not chunks:
        raise RuntimeError("The ChromaDB collection is empty. Ingest documents before exporting.")

    with output_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            record = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "source": chunk.source,
                "page_number": chunk.page_number,
                "content": chunk.content,
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Exported {len(chunks)} chunks to {output_path}")


if __name__ == "__main__":
    main()
