# Advanced RAG Engine

A production-oriented Retrieval-Augmented Generation (RAG) system built with Python, FastAPI, ChromaDB, and Anthropic Claude.

The project explores how to build a reliable RAG pipeline that retrieves relevant information, generates grounded answers, validates citations, and abstains when the available evidence is insufficient.

## Architecture

```mermaid
flowchart TD
    A[PDF / TXT / Markdown] --> B[Document Ingestion]
    B --> C[Normalization]
    C --> D[Token-aware Chunking]
    D --> E[Embedding Generation]
    E --> F[ChromaDB]

    G[User Query] --> H[Query Processing]
    H --> I[Dense Retrieval]
    H --> J[BM25 Retrieval]
    I --> K[Hybrid Fusion]
    J --> K
    K --> L[Cross-Encoder Reranking]
    L --> M[Grounded Prompt]
    M --> N[LLM Generation]
    N --> O[Citation Validation]
    O --> P[Grounding Evaluation]
    P --> Q[Answer / Abstention]
```

## Key Features

- **Document ingestion:** Supports PDF, TXT, and Markdown documents.
- **Token-aware chunking:** Splits documents into manageable, overlapping chunks.
- **Semantic retrieval:** Generates embeddings using Sentence Transformers.
- **Persistent vector storage:** Stores and retrieves embeddings using ChromaDB.
- **BM25 retrieval:** Adds keyword-based retrieval alongside semantic search.
- **Hybrid retrieval:** Combines dense and sparse retrieval using Reciprocal Rank Fusion.
- **Cross-encoder reranking:** Reorders retrieved results based on query relevance.
- **Grounded generation:** Uses retrieved context to generate evidence-based responses.
- **Citation validation:** Validates references against retrieved source material.
- **Abstention:** Avoids answering when sufficient supporting evidence is unavailable.
- **Grounding evaluation:** Evaluates generated claims against retrieved evidence.
- **Evaluation framework:** Measures retrieval quality using ranking and relevance metrics.
- **FastAPI:** Exposes health, readiness, and query endpoints.
- **Docker:** Supports containerized deployment.

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python 3.12 |
| API | FastAPI |
| Embeddings | Sentence Transformers |
| Vector database | ChromaDB |
| Sparse retrieval | BM25 |
| Retrieval fusion | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| LLM | Anthropic Claude |
| Validation | Pydantic |
| Testing | Pytest |
| Code quality | Ruff, Mypy |
| Environment and dependencies | uv |
| Deployment | Docker, Docker Compose |

## Project Structure

```text
advanced-rag-engine/
├── data/
│   ├── documents/
│   └── evaluation/
├── scripts/
│   ├── benchmark_retrieval.py
│   ├── export_evaluation_chunks.py
│   ├── ingest_documents.py
│   └── test_anthropic_connection.py
├── src/rag_engine/
│   ├── api/
│   ├── chunking/
│   ├── core/
│   ├── embeddings/
│   ├── evaluation/
│   ├── generation/
│   ├── ingestion/
│   ├── reranking/
│   ├── retrieval/
│   ├── schemas/
│   ├── services/
│   └── vectorstore/
├── tests/
│   ├── integration/
│   └── unit/
├── Dockerfile
├── compose.yaml
├── pyproject.toml
└── uv.lock
```

## Getting Started

### Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- An Anthropic API key for LLM-powered generation

### Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/advanced-rag-engine.git
cd advanced-rag-engine
```

Install dependencies:

```bash
uv sync
```

Configure environment variables:

```bash
cp .env.example .env
```

Add your API credentials and configuration to `.env`.

### Ingest Documents

```bash
uv run python scripts/ingest_documents.py
```

### Start the API

```bash
uv run uvicorn rag_engine.api.app:create_app --factory --host 0.0.0.0 --port 8000
```

### Query the API

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the debt-to-income guideline?"
  }'
```

The API also exposes health and readiness endpoints.

## Docker Deployment

Build the container:

```bash
docker compose build
```

Ingest the documents:

```bash
docker compose run --rm api python scripts/ingest_documents.py
```

Start the service:

```bash
docker compose up -d
```

The API is available at:

```text
http://localhost:8000
```

## Retrieval Evaluation

The initial benchmark uses a small synthetic policy corpus containing 8 documents, 9 indexed chunks, and 24 evaluation queries.

| Retrieval Strategy | MRR | Recall@5 | nDCG@5 |
|---|---:|---:|---:|
| Dense | 0.9181 | 0.9792 | 0.9190 |
| BM25 | 1.0000 | 1.0000 | 0.9894 |
| Hybrid | 0.9514 | 1.0000 | 0.9486 |
| Reranked | 1.0000 | 1.0000 | 0.9825 |

These results validate the evaluation pipeline on the initial dataset. They should not be interpreted as evidence of general performance because the corpus and evaluation set are small.

Run the benchmark with:

```bash
uv run python scripts/benchmark_retrieval.py
```

## Testing and Code Quality

Run the test suite:

```bash
uv run pytest
```

Run linting:

```bash
uv run ruff check .
```

Check formatting:

```bash
uv run ruff format --check .
```

Run static type checking:

```bash
uv run mypy
```

## Engineering Considerations

The implementation focuses on:

- Separating ingestion, retrieval, generation, and evaluation responsibilities.
- Keeping the LLM provider interface independent of the retrieval pipeline.
- Combining semantic and keyword retrieval.
- Validating citations rather than trusting generated references.
- Supporting abstention when evidence is insufficient.
- Persisting vector data across container restarts.
- Testing individual components and end-to-end integration.

## Current Limitations and Future Work

- Expand the document corpus and evaluation dataset.
- Evaluate retrieval quality on more diverse real-world documents.
- Add more systematic retrieval and generation comparisons.
- Improve observability, latency measurement, and production monitoring.
- Explore additional LLM providers and retrieval strategies.

## License

No open-source license has been added yet. All rights remain with the copyright holder unless a license is explicitly added.
