import hashlib
from typing import cast

from transformers import AutoTokenizer

from rag_engine.schemas.chunk import Chunk
from rag_engine.schemas.document import Document


class TokenChunker:
    """Split documents into overlapping tokenizer-based chunks."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size_tokens: int = 200,
        overlap_tokens: int = 30,
    ) -> None:
        if chunk_size_tokens < 1:
            raise ValueError("chunk_size_tokens must be at least 1")

        if overlap_tokens < 0:
            raise ValueError("overlap_tokens cannot be negative")

        if overlap_tokens >= chunk_size_tokens:
            raise ValueError("overlap_tokens must be smaller than chunk_size_tokens")

        self.chunk_size_tokens = chunk_size_tokens
        self.overlap_tokens = overlap_tokens

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
        )

        if not self.tokenizer.is_fast:
            raise ValueError("A fast tokenizer is required for offset mapping")

    def chunk(self, document: Document) -> list[Chunk]:
        """Split a document using the embedding model's tokenizer."""

        content = document.content

        if not content.strip():
            raise ValueError("Cannot chunk a document with empty content")

        encoded = self.tokenizer(
            content,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )

        offsets = cast(
            list[tuple[int, int]],
            encoded["offset_mapping"],
        )

        if not offsets:
            raise ValueError("Tokenizer produced no tokens")

        chunks: list[Chunk] = []
        start_token = 0

        while start_token < len(offsets):
            end_token = min(
                start_token + self.chunk_size_tokens,
                len(offsets),
            )

            start_char = offsets[start_token][0]
            end_char = offsets[end_token - 1][1]

            raw_content = content[start_char:end_char]

            leading_whitespace = len(raw_content) - len(raw_content.lstrip())
            trailing_whitespace = len(raw_content) - len(raw_content.rstrip())

            actual_start = start_char + leading_whitespace
            actual_end = end_char - trailing_whitespace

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

            if end_token == len(offsets):
                break

            start_token = end_token - self.overlap_tokens

        return chunks
