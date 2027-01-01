import logging
import os
import re
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from threading import RLock
from typing import Any, cast

import chromadb
import numpy as np
from chromadb import Collection, QueryResult
from chromadb.api.client import Client
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError
from filelock import FileLock

from rag_engine.core.config import get_settings
from rag_engine.embeddings.service import EmbeddingService
from rag_engine.schemas.chunk import Chunk
from rag_engine.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_KEY = "embedding_model"
LOCK_FILE_NAME = ".rag-engine.lock"
INDEX_VERSION_FILE_NAME = "index-version"


class EmbeddingModelMismatchError(RuntimeError):
    """Raised when the index was built with a different embedding model."""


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

        self.embedding_service = embedding_service or EmbeddingService()

        # A service without a model name cannot be identified, so nothing is recorded for it.
        model_name = getattr(self.embedding_service, "model_name", None)
        self.embedding_model_name = model_name if isinstance(model_name, str) else None

        self._thread_lock = RLock()
        self._process_lock = FileLock(
            self.persist_directory / LOCK_FILE_NAME,
            poll_interval=0.01,
        )

        with self._exclusive_access():
            self.client = self._create_client()
            self.collection: Collection = self._open_collection()
            has_unverified_embeddings = self._has_unverified_embeddings()

        if has_unverified_embeddings:
            logger.warning(
                "Collection %r does not record its embedding model. "
                "Run document ingestion once to rebuild it.",
                self.collection_name,
            )

    @contextmanager
    def _exclusive_access(self) -> Iterator[None]:
        """Serialize access to Chroma across threads and processes.

        Chroma is not safe for use by several processes: even reads apply pending writes, so
        a query racing with ingestion can fail or bring back a deleted chunk. Embedding is
        slow and must stay outside this block.
        """
        with self._thread_lock, self._process_lock:
            yield

    def _create_client(self) -> Client:
        client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # The declared return type omits close(), which reload() needs.
        return cast(Client, client)

    @property
    def _rebuild_collection_name(self) -> str:
        return f"{self.collection_name}-rebuild"

    @property
    def _collection_metadata(self) -> dict[str, Any]:
        metadata = {"hnsw:space": "cosine"}

        if self.embedding_model_name is not None:
            metadata[EMBEDDING_MODEL_KEY] = self.embedding_model_name

        return metadata

    def _open_collection(self) -> Collection:
        """Open the collection, finishing an interrupted rebuild or creating it if needed."""
        try:
            return self.client.get_collection(self.collection_name)
        except NotFoundError:
            pass

        try:
            # A rebuild removes the live collection only once its replacement is complete.
            rebuilt = self.client.get_collection(self._rebuild_collection_name)
        except NotFoundError:
            return self.client.get_or_create_collection(
                name=self.collection_name,
                metadata=self._collection_metadata,
            )

        rebuilt.modify(name=self.collection_name)
        self._mark_changed()
        return rebuilt

    def get_index_version(self) -> str | None:
        """Return a token that changes whenever any process writes to the index.

        None means nothing has been written since versions were introduced.
        """
        try:
            return (self.persist_directory / INDEX_VERSION_FILE_NAME).read_text(encoding="utf-8")
        except FileNotFoundError:
            return None

    def _mark_changed(self) -> None:
        """Record a new index version. Callers hold exclusive access."""
        version_file = self.persist_directory / INDEX_VERSION_FILE_NAME
        temporary_file = version_file.with_suffix(".tmp")
        temporary_file.write_text(uuid.uuid4().hex, encoding="utf-8")
        # Replacing is atomic, so readers never see a partly written version.
        os.replace(temporary_file, version_file)

    def reload(self) -> None:
        """Reopen the store to pick up changes written by other processes.

        Chroma keeps the vector index in memory and does not notice external writes. It is
        shared by all clients of a path within one process, so any other VectorStore for this
        path must be closed first for the reopened index to be fresh.
        """
        with self._exclusive_access():
            self.client.close()
            self.client = self._create_client()
            self.collection = self._open_collection()

    def close(self) -> None:
        """Release the underlying client. The store cannot be used afterwards."""
        with self._exclusive_access():
            self.client.close()

    def _recorded_embedding_model(self) -> str | None:
        """Return the embedding model recorded when the collection was created."""
        recorded = (self.collection.metadata or {}).get(EMBEDDING_MODEL_KEY)
        return recorded if isinstance(recorded, str) else None

    def _has_unverified_embeddings(self) -> bool:
        """Return whether stored embeddings come from an unrecorded model."""
        return (
            self.embedding_model_name is not None
            and self._recorded_embedding_model() is None
            and self.collection.count() > 0
        )

    def ensure_embedding_model_matches(self) -> None:
        """Raise when stored embeddings are known to come from another model."""
        recorded = self._recorded_embedding_model()

        if (
            recorded is not None
            and self.embedding_model_name is not None
            and recorded != self.embedding_model_name
        ):
            raise EmbeddingModelMismatchError(
                f"The index was built with embedding model {recorded!r}, but "
                f"{self.embedding_model_name!r} is configured. Run document ingestion to rebuild "
                "the index, then restart the application."
            )

    def needs_embedding_rebuild(self) -> bool:
        """Return whether stored embeddings are incompatible with the current model."""
        with self._exclusive_access():
            if (
                self.embedding_model_name is not None
                and self._recorded_embedding_model() != self.embedding_model_name
            ):
                return True

            stored = self.collection.get(limit=1, include=["embeddings"])["embeddings"]

            if stored is None or len(stored) == 0:
                return False

            # The same model name can still refer to a model with another output size.
            current = self.embedding_service.embed_query("embedding dimension check")
            return len(stored[0]) != len(current)

    def rebuild_embeddings(self, batch_size: int = 500) -> int:
        """Re-embed every stored chunk with the current model and return the count.

        The replacement is built separately, so a failure leaves the live index untouched.
        Source hashes are dropped because chunk boundaries depend on the model's tokenizer:
        the next ingestion then processes every available file again.
        """
        chunks = self.get_all_chunks()

        with self._exclusive_access():
            try:
                self.client.delete_collection(self._rebuild_collection_name)
            except NotFoundError:
                pass

            replacement = self.client.create_collection(
                name=self._rebuild_collection_name,
                metadata=self._collection_metadata,
            )

        for start in range(0, len(chunks), batch_size):
            self._write_chunks(replacement, chunks[start : start + batch_size])

        with self._exclusive_access():
            self.client.delete_collection(self.collection_name)
            replacement.modify(name=self.collection_name)
            self.collection = replacement
            self._mark_changed()

        return len(chunks)

    def add_chunks(
        self,
        chunks: list[Chunk],
        *,
        source_hash: str | None = None,
    ) -> None:
        """Generate embeddings and store document chunks."""
        if not chunks:
            raise ValueError("chunks cannot be empty")

        with self._exclusive_access():
            self.ensure_embedding_model_matches()

            if self._has_unverified_embeddings():
                raise EmbeddingModelMismatchError(
                    "The index does not record its embedding model. "
                    "Rebuild its embeddings before adding chunks."
                )

        self._write_chunks(self.collection, chunks, source_hash=source_hash)

    def _write_chunks(
        self,
        collection: Collection,
        chunks: list[Chunk],
        *,
        source_hash: str | None = None,
    ) -> None:
        """Embed chunks and write them to the given collection."""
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

        with self._exclusive_access():
            collection.upsert(
                ids=[chunk.chunk_id for chunk in chunks],
                embeddings=embeddings,
                documents=[chunk.content for chunk in chunks],
                metadatas=cast(Any, metadatas),
            )
            self._mark_changed()

    def get_source_hash(self, source: str) -> str | None:
        """Return the indexed file hash when all its chunks agree."""
        with self._exclusive_access():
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

        with self._exclusive_access():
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

        with self._exclusive_access():
            old_records = self.collection.get(
                where={"source": source},
                include=["metadatas"],
            )

        # Write the replacement before deleting stale chunks.
        self.add_chunks(chunks, source_hash=source_hash)

        new_ids = {chunk.chunk_id for chunk in chunks}
        stale_ids = [chunk_id for chunk_id in old_records["ids"] if chunk_id not in new_ids]

        if stale_ids:
            with self._exclusive_access():
                self.collection.delete(ids=stale_ids)
                self._mark_changed()

    def delete_source(self, source: str) -> int:
        """Delete all chunks belonging to a source and return the count."""
        if not source:
            raise ValueError("source cannot be empty")

        with self._exclusive_access():
            records = self.collection.get(
                where={"source": source},
                include=["metadatas"],
            )

            ids = records["ids"]

            if ids:
                self.collection.delete(ids=ids)
                self._mark_changed()

        return len(ids)

    def get_chunk_ids(self) -> frozenset[str]:
        """Return the IDs of all stored chunks, including writes by other processes."""
        with self._exclusive_access():
            try:
                records = self.collection.get(include=[])
            except NotFoundError:
                # Another process replaced the collection during a rebuild.
                self.reload()
                records = self.collection.get(include=[])

            return frozenset(records["ids"])

    def get_all_chunks(self, batch_size: int = 500) -> list[Chunk]:
        """Retrieve all stored chunks from ChromaDB in batches."""
        if not 1 <= batch_size <= 10000:
            raise ValueError("batch_size must be between 1 and 10000")

        with self._exclusive_access():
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

        with self._exclusive_access():
            try:
                is_empty = self.collection.count() == 0
            except NotFoundError:
                self.reload()
                is_empty = self.collection.count() == 0

        if is_empty:
            return []

        query_embedding = self.embedding_service.embed_query(query)

        with self._exclusive_access():
            self.ensure_embedding_model_matches()

            try:
                results = self._query_collection(query_embedding, limit, where)
                is_stale = None in (results["documents"] or [[]])[0]
            except NotFoundError:
                is_stale = True

            if is_stale:
                # Another process deleted a matching chunk or replaced the collection.
                self.reload()
                self.ensure_embedding_model_matches()
                results = self._query_collection(query_embedding, limit, where)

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

    def _query_collection(
        self,
        query_embedding: list[float],
        limit: int,
        where: dict[str, str | int | float | bool] | None,
    ) -> QueryResult:
        """Run one similarity query against the open collection."""
        return self.collection.query(
            query_embeddings=cast(
                list[Sequence[float]],
                [query_embedding],
            ),
            n_results=max(1, min(limit, self.collection.count())),
            where=cast(Any, where) if where is not None else None,
            include=["documents", "metadatas", "distances"],
        )
