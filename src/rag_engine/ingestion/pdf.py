import hashlib
from pathlib import Path

from pypdf import PdfReader

from rag_engine.ingestion.base import DocumentLoader
from rag_engine.schemas.document import Document


class PDFLoader(DocumentLoader):
    """Load PDF files and extract text page by page."""

    def load(self, file_path: Path) -> list[Document]:
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if not file_path.is_file():
            raise ValueError(f"Expected a file, received: {file_path}")

        if file_path.suffix.lower() != ".pdf":
            raise ValueError(f"Unsupported file extension: {file_path.suffix}")

        reader = PdfReader(file_path)
        source = file_path.name
        documents: list[Document] = []

        for page_number, page in enumerate(reader.pages, start=1):
            content = page.extract_text()

            if not content or not content.strip():
                continue

            content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

            identity = f"{source}:{page_number}:{content_hash}"
            document_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()

            documents.append(
                Document(
                    document_id=document_id,
                    content=content,
                    source=source,
                    file_type="pdf",
                    page_number=page_number,
                    content_hash=content_hash,
                )
            )

        if not documents:
            raise ValueError(f"No extractable text found in PDF: {file_path}")

        return documents
