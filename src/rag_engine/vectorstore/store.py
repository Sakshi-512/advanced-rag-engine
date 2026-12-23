import re
from collections.abc import Sequence
from typing import Any, cast

import chromadb
import numpy as np
from chromadb import Collection
from chromadb.config import Settings as ChromaSettings

from rag_engine.core.config import get_settings
from rag_engine.embeddings.service import EmbeddingService
from rag_engine.schemas.chunk import Chunk
from rag_engine.schemas.retrieval import RetrievedChunk


class VectorStore:
    """Manage persistent vector storage using ChromaDB."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        settings = get_settings()

        self.persist_directory = settings.chroma_persist_directory
        self.collection_name = settings.chroma_collection_name
        self.retrieval_top_k = settings.retrieval_top_k

        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        self.collection: Collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self.embedding_service = embedding_service or EmbeddingService()

    def add_chunks(
        self,
        chunks: list[Chunk],
        *,
        source_hash: str | None = None,
    ) -> None:
        """Generate embeddings and store document chunks."""
        if not chunks:
            raise ValueError("chunks cannot be empty")

        embeddings = np.asarray(
            self.embedding_service.embed_texts([chunk.content for chunk in chunks]),
            dtype=np.float32,
        )

        metadatas: list[dict[str, str | int]] = []

        for chunk in chunks:
            metadata: dict[str, str | int] = {
                "document_id": chunk.document_id,
                "source": chunk.source,
                "file_type": chunk.file_type,
                "page_number": chunk.page_number or 0,
                "chunk_index": chunk.chunk_index,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "content_hash": chunk.content_hash,
            }

            if source_hash is not None:
                metadata["source_hash"] = source_hash

            metadatas.append(metadata)

        self.collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.content for chunk in chunks],
            metadatas=cast(Any, metadatas),
        )

    def get_source_hash(self, source: str) -> str | None:
        """Return the indexed file hash when all its chunks agree."""
        records = self.collection.get(
            where={"source": source},
            include=["metadatas"],
        )

        if not records["ids"]:
            return None

        metadatas = records["metadatas"]

        if metadatas is None:
            raise RuntimeError("ChromaDB returned incomplete source metadata")

        hashes = {metadata.get("source_hash") for metadata in metadatas if metadata is not None}

        if len(hashes) != 1:
            return None

        source_hash = next(iter(hashes))

        return source_hash if isinstance(source_hash, str) else None

    def get_all_sources(self, batch_size: int = 500) -> set[str]:
        """Return all distinct source paths stored in ChromaDB."""
        if not 1 <= batch_size <= 10000:
            raise ValueError("batch_size must be between 1 and 10000")

        total_count = self.collection.count()
        sources: set[str] = set()

        for offset in range(0, total_count, batch_size):
            records = self.collection.get(
                limit=batch_size,
                offset=offset,
                include=["metadatas"],
            )

            metadatas = records["metadatas"]

            if metadatas is None:
                raise RuntimeError("ChromaDB returned incomplete source metadata")

            for metadata in metadatas:
                if metadata is None:
                    raise RuntimeError("ChromaDB returned incomplete source metadata")

                source = metadata.get("source")

                if not isinstance(source, str):
                    raise RuntimeError("ChromaDB returned an invalid source path")

                sources.add(source)

        return sources

    def replace_source_chunks(
        self,
        source: str,
        chunks: list[Chunk],
        source_hash: str,
    ) -> None:
        """Replace all indexed chunks belonging to one source file."""
        if not source:
            raise ValueError("source cannot be empty")

        if not chunks:
            raise ValueError("chunks cannot be empty")

        if any(chunk.source != source for chunk in chunks):
            raise ValueError("all chunks must belong to the specified source")

        if re.fullmatch(r"[a-f0-9]{64}", source_hash) is None:
            raise ValueError("source_hash must be a SHA-256 hex digest")

        old_records = self.collection.get(
            where={"source": source},
            include=["metadatas"],
        )

        # Write the replacement before deleting stale chunks.
        self.add_chunks(chunks, source_hash=source_hash)

        new_ids = {chunk.chunk_id for chunk in chunks}
        stale_ids = [chunk_id for chunk_id in old_records["ids"] if chunk_id not in new_ids]

        if stale_ids:
            self.collection.delete(ids=stale_ids)

    def delete_source(self, source: str) -> int:
        """Delete all chunks belonging to a source and return the count."""
        if not source:
            raise ValueError("source cannot be empty")

        records = self.collection.get(
            where={"source": source},
            include=["metadatas"],
        )

        ids = records["ids"]

        if ids:
            self.collection.delete(ids=ids)

        return len(ids)

    def get_all_chunks(self, batch_size: int = 500) -> list[Chunk]:
        """Retrieve all stored chunks from ChromaDB in batches."""
        if not 1 <= batch_size <= 10000:
            raise ValueError("batch_size must be between 1 and 10000")

        total_count = self.collection.count()
        chunks: list[Chunk] = []

        for offset in range(0, total_count, batch_size):
            records = self.collection.get(
                limit=batch_size,
                offset=offset,
                include=["documents", "metadatas"],
            )

            ids = records["ids"]
            documents = records["documents"]
            metadatas = records["metadatas"]

            if documents is None or metadatas is None:
                raise RuntimeError("ChromaDB returned incomplete chunk data")

            for chunk_id, content, metadata in zip(
                ids,
                documents,
                metadatas,
                strict=True,
            ):
                if content is None or metadata is None:
                    raise RuntimeError("ChromaDB returned incomplete chunk data")

                metadata_values = cast(dict[str, Any], metadata)
                page_number = int(metadata_values["page_number"])

                chunk = Chunk.model_validate(
                    {
                        "chunk_id": chunk_id,
                        "document_id": metadata_values["document_id"],
                        "content": content,
                        "source": metadata_values["source"],
                        "file_type": metadata_values["file_type"],
                        "page_number": page_number if page_number != 0 else None,
                        "chunk_index": metadata_values["chunk_index"],
                        "start_char": metadata_values["start_char"],
                        "end_char": metadata_values["end_char"],
                        "content_hash": metadata_values["content_hash"],
                    }
                )

                chunks.append(chunk)

        return chunks

    def search(
        self,
        query: str,
        top_k: int | None = None,
        where: dict[str, str | int | float | bool] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the most similar chunks for a query."""
        if not query.strip():
            raise ValueError("query cannot be empty or whitespace-only")

        limit = self.retrieval_top_k if top_k is None else top_k

        if limit < 1 or limit > 100:
            raise ValueError("top_k must be between 1 and 100")

        collection_count = self.collection.count()

        if collection_count == 0:
            return []

        query_embedding = self.embedding_service.embed_query(query)

        results = self.collection.query(
            query_embeddings=cast(
                list[Sequence[float]],
                [query_embedding],
            ),
            n_results=min(limit, collection_count),
            where=cast(Any, where) if where is not None else None,
            include=["documents", "metadatas", "distances"],
        )

        ids = results["ids"]

        if not ids or not ids[0]:
            return []

        documents = results["documents"]
        metadatas = results["metadatas"]
        distances = results["distances"]

        if documents is None or metadatas is None or distances is None:
            raise RuntimeError("ChromaDB returned incomplete search results")

        retrieved_chunks: list[RetrievedChunk] = []

        for chunk_id, content, metadata, distance in zip(
            ids[0],
            documents[0],
            metadatas[0],
            distances[0],
            strict=True,
        ):
            if content is None or metadata is None:
                raise RuntimeError("ChromaDB returned incomplete chunk data")

            metadata_values = cast(dict[str, Any], metadata)
            page_number = int(metadata_values["page_number"])

            chunk = Chunk.model_validate(
                {
                    "chunk_id": chunk_id,
                    "document_id": metadata_values["document_id"],
                    "content": content,
                    "source": metadata_values["source"],
                    "file_type": metadata_values["file_type"],
                    "page_number": page_number if page_number != 0 else None,
                    "chunk_index": metadata_values["chunk_index"],
                    "start_char": metadata_values["start_char"],
                    "end_char": metadata_values["end_char"],
                    "content_hash": metadata_values["content_hash"],
                }
            )

            retrieved_chunks.append(
                RetrievedChunk(
                    chunk=chunk,
                    distance=float(distance),
                )
            )

        return retrieved_chunks
