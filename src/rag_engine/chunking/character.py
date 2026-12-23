import hashlib

from rag_engine.schemas.chunk import Chunk
from rag_engine.schemas.document import Document


class CharacterChunker:
    """Split documents into overlapping chunks using natural text boundaries."""

    def __init__(
        self,
        chunk_size_chars: int = 1000,
        overlap_chars: int = 150,
    ) -> None:
        if chunk_size_chars < 1:
            raise ValueError("chunk_size_chars must be at least 1")

        if overlap_chars < 0:
            raise ValueError("overlap_chars cannot be negative")

        if overlap_chars >= chunk_size_chars:
            raise ValueError("overlap_chars must be smaller than chunk_size_chars")

        self.chunk_size_chars = chunk_size_chars
        self.overlap_chars = overlap_chars

    def _find_boundary(self, content: str, start: int, end: int) -> int:
        """Find the best natural boundary within the allowed window."""

        search_start = start + max(
            self.overlap_chars + 1,
            int(self.chunk_size_chars * 0.8),
        )

        # Prefer paragraph boundaries.
        boundary = content.rfind("\n\n", search_start, end)
        if boundary > start + self.overlap_chars:
            return boundary

        # Otherwise, prefer line boundaries.
        boundary = content.rfind("\n", search_start, end)
        if boundary > start + self.overlap_chars:
            return boundary

        # Otherwise, prefer word boundaries.
        boundary = max(
            content.rfind(" ", search_start, end),
            content.rfind("\t", search_start, end),
        )

        if boundary > start + self.overlap_chars:
            return boundary

        # No suitable natural boundary found.
        return end

    def chunk(self, document: Document) -> list[Chunk]:
        """Split a document into overlapping chunks."""

        content = document.content

        if not content.strip():
            raise ValueError("Cannot chunk a document with empty content")

        chunks: list[Chunk] = []
        start = 0

        while start < len(content):
            target_end = min(
                start + self.chunk_size_chars,
                len(content),
            )
            # Avoid creating a tiny trailing chunk.
            # The configured size is a target, not an absolute limit.
            if len(content) - target_end <= self.overlap_chars:
                target_end = len(content)

            end = target_end

            if target_end < len(content):
                end = self._find_boundary(content, start, target_end)

            raw_content = content[start:end]

            leading_whitespace = len(raw_content) - len(raw_content.lstrip())
            trailing_whitespace = len(raw_content) - len(raw_content.rstrip())

            actual_start = start + leading_whitespace
            actual_end = end - trailing_whitespace

            chunk_content = content[actual_start:actual_end]

            if chunk_content:
                content_hash = hashlib.sha256(chunk_content.encode("utf-8")).hexdigest()

                identity = (
                    f"{document.document_id}:"
                    f"{len(chunks)}:"
                    f"{actual_start}:"
                    f"{actual_end}:"
                    f"{content_hash}"
                )

                chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()

                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        document_id=document.document_id,
                        content=chunk_content,
                        source=document.source,
                        file_type=document.file_type,
                        page_number=document.page_number,
                        chunk_index=len(chunks),
                        start_char=actual_start,
                        end_char=actual_end,
                        content_hash=content_hash,
                    )
                )

            if end == len(content):
                break

            start = end - self.overlap_chars

        return chunks
