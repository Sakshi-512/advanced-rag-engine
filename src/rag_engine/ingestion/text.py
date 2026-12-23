import hashlib
from pathlib import Path
from typing import Literal

from rag_engine.ingestion.base import DocumentLoader
from rag_engine.schemas.document import Document


class TextLoader(DocumentLoader):
    """Load plain-text and Markdown files."""

    def load(self, file_path: Path) -> list[Document]:
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if not file_path.is_file():
            raise ValueError(f"Expected a file, received: {file_path}")

        suffix = file_path.suffix.lower()

        if suffix not in {".txt", ".md"}:
            raise ValueError(f"Unsupported file extension: {suffix}")

        file_type: Literal["txt", "md"] = "txt" if suffix == ".txt" else "md"

        content = file_path.read_text(encoding="utf-8")

        if not content.strip():
            raise ValueError(f"File contains no usable text: {file_path}")

        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

        source = file_path.name

        identity = f"{source}:{content_hash}"
        document_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()

        document = Document(
            document_id=document_id,
            content=content,
            source=source,
            file_type=file_type,
            content_hash=content_hash,
        )

        return [document]
