import argparse
import hashlib
from pathlib import Path

from rag_engine.chunking.token import TokenChunker
from rag_engine.core.config import get_settings
from rag_engine.ingestion.factory import get_document_loader
from rag_engine.ingestion.normalizer import DocumentNormalizer
from rag_engine.vectorstore.store import VectorStore

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def calculate_file_hash(file_path: Path) -> str:
    """Calculate the SHA-256 hash of a source file."""
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def main() -> None:
    """Synchronize source files and their chunks with ChromaDB."""
    parser = argparse.ArgumentParser(
        description="Synchronize PDF, TXT, and Markdown documents with ChromaDB."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/documents"),
        help="Directory containing source documents.",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Delete indexed sources that no longer exist in the input directory.",
    )
    args = parser.parse_args()

    input_directory = args.input.resolve()

    if input_directory.exists() and not input_directory.is_dir():
        raise NotADirectoryError(f"Expected a directory: {input_directory}")

    input_directory.mkdir(parents=True, exist_ok=True)

    files = sorted(
        path
        for path in input_directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not files:
        raise RuntimeError(
            f"No PDF, TXT, or Markdown documents found in {input_directory}. "
            "Add documents before running ingestion."
        )

    settings = get_settings()

    normalizer = DocumentNormalizer()
    chunker = TokenChunker(model_name=settings.embedding_model_name)
    vector_store = VectorStore()

    current_sources = {file_path.relative_to(input_directory).as_posix() for file_path in files}
    indexed_sources = vector_store.get_all_sources()

    added = 0
    updated = 0
    skipped = 0
    total_documents = 0
    total_chunks = 0

    print(f"Found {len(files)} document files.")

    for file_path in files:
        source = file_path.relative_to(input_directory).as_posix()
        source_hash = calculate_file_hash(file_path)

        if vector_store.get_source_hash(source) == source_hash:
            skipped += 1
            print(f"Unchanged: {source}")
            continue

        loader = get_document_loader(file_path)
        loaded_documents = loader.load(file_path)

        file_chunks = []

        for document in loaded_documents:
            document = document.model_copy(update={"source": source})
            normalized_document = normalizer.normalize(document)
            file_chunks.extend(chunker.chunk(normalized_document))

        if not file_chunks:
            raise RuntimeError(f"No chunks were generated for {source}")

        if calculate_file_hash(file_path) != source_hash:
            raise RuntimeError(f"File changed during ingestion: {source}. Run ingestion again.")

        is_update = source in indexed_sources

        vector_store.replace_source_chunks(
            source=source,
            chunks=file_chunks,
            source_hash=source_hash,
        )

        indexed_sources.add(source)

        if is_update:
            updated += 1
            action = "Updated"
        else:
            added += 1
            action = "Added"

        total_documents += len(loaded_documents)
        total_chunks += len(file_chunks)

        print(
            f"{action}: {source} ({len(loaded_documents)} document(s), {len(file_chunks)} chunk(s))"
        )

    deleted = 0

    if args.sync:
        removed_sources = sorted(indexed_sources - current_sources)

        for source in removed_sources:
            deleted += vector_store.delete_source(source)
            print(f"Deleted: {source}")

    print("\nDocument synchronization completed.")
    print(f"Files discovered: {len(files)}")
    print(f"Files added: {added}")
    print(f"Files updated: {updated}")
    print(f"Files unchanged: {skipped}")
    print(f"Documents processed: {total_documents}")
    print(f"Chunks indexed: {total_chunks}")

    if args.sync:
        print(f"Stale chunks deleted: {deleted}")
    else:
        print("Deletion of missing source files: disabled (use --sync to enable).")


if __name__ == "__main__":
    main()
