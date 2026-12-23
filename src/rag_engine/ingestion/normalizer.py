import hashlib
import re

from rag_engine.schemas.document import Document


class DocumentNormalizer:
    """Normalize extracted document text without losing meaningful structure."""

    def normalize(self, document: Document) -> Document:
        content = document.content

        # Remove null characters.
        content = content.replace("\x00", "")

        # Standardize line endings.
        content = content.replace("\r\n", "\n").replace("\r", "\n")

        # Remove trailing spaces and tabs from individual lines.
        lines = [line.rstrip(" \t") for line in content.split("\n")]
        content = "\n".join(lines)

        # Collapse excessive blank lines while preserving paragraph breaks.
        content = re.sub(r"\n{3,}", "\n\n", content)

        # Remove unnecessary whitespace at document boundaries.
        content = content.strip()

        if not content:
            raise ValueError(
                f"Document contains no usable text after normalization: {document.source}"
            )

        # Recalculate the hash because the content has changed.
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

        # Preserve the loader's deterministic ID strategy.
        if document.page_number is None:
            identity = f"{document.source}:{content_hash}"
        else:
            identity = f"{document.source}:{document.page_number}:{content_hash}"

        document_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()

        return Document(
            document_id=document_id,
            content=content,
            source=document.source,
            file_type=document.file_type,
            page_number=document.page_number,
            content_hash=content_hash,
        )
