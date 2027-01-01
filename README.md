# Advanced RAG Engine

A retrieval-augmented generation (RAG) service built with Python, FastAPI, ChromaDB and Anthropic Claude.

It answers questions from your own documents. It combines keyword and semantic search, reranks the results with a cross-encoder and asks Claude for a cited answer. It then checks the citations and each claim against the retrieved text, and declines to answer when the documents have nothing relevant.

This is a portfolio project. It is built and tested carefully, but it has only been evaluated on a small sample corpus and has not been run in production.

## Contents

- [How a query is answered](#how-a-query-is-answered)
- [Ingestion and the index](#ingestion-and-the-index)
- [Verification](#verification)
- [Local setup](#local-setup)
- [Docker](#docker)
- [API](#api)
- [Configuration](#configuration)
- [Tests and quality checks](#tests-and-quality-checks)
- [Benchmark results](#benchmark-results)
- [Limitations](#limitations)

## How a query is answered

```mermaid
flowchart TD
    Q[POST /query] --> RL[Rate limit and API key check]
    RL --> D[Dense search<br/>all-MiniLM-L6-v2 + ChromaDB]
    RL --> K[BM25 keyword search]
    D --> F[Reciprocal Rank Fusion]
    K --> F
    F --> R[Cross-encoder reranking<br/>ms-marco-MiniLM-L-6-v2]
    R --> T{Any chunk above<br/>the relevance cutoff?}
    T -- no --> A[Abstain without calling Claude]
    T -- yes --> G[Claude answers with<br/>STATUS line and S1, S2 citations]
    G --> C[Citation validation]
    C --> V[Claim-by-claim grounding check<br/>second Claude call]
    V --> OUT[Answer + verification_status]
```

1. **Retrieval.** The query runs through dense search (sentence-transformer embeddings in ChromaDB) and BM25 keyword search. Each returns the top 20 chunks (`RAG_RETRIEVAL_TOP_K`).
2. **Fusion.** Reciprocal Rank Fusion (k = 60) merges the two lists by rank, so neither score scale dominates.
3. **Reranking.** A cross-encoder scores each fused candidate against the query and keeps the top 5 (`RAG_RERANK_TOP_K`).
4. **Relevance cutoff.** Chunks scoring below `RAG_RERANK_MIN_SCORE` (default `-6.0`) are discarded. If none remain, the service abstains without calling Claude. The default comes from the benchmark data; see [Benchmark results](#benchmark-results).
5. **Generation.** Claude receives the chunks labelled `[S1]`, `[S2]`, and so on. It must start with `STATUS: ANSWERABLE` or `STATUS: ABSTAIN` and cite its sources, for example `[S1]` or `[S1, S2]`.
6. **Verification.** Citations are checked against the supplied sources. A second Claude call then judges each claim as supported, contradicted or insufficient. See [Verification](#verification).

Claude responses are only used when the API reports that they finished normally (`end_turn` or `stop_sequence`). A response cut off at the token limit or declined by Claude's safety checks is rejected with HTTP 502, never shown as a complete answer. Refusal fallback (`fallbacks: "default"`) is on by default: when the configured model declines, the API may answer on a fallback model in the same request. Set `RAG_LLM_REFUSAL_FALLBACK=false` to turn it off.

## Ingestion and the index

```bash
uv run python scripts/ingest_documents.py            # add and update files
uv run python scripts/ingest_documents.py --sync     # also remove deleted files
```

The command reads PDF, TXT and Markdown files from `data/documents`. It normalizes the text, splits it into 200-token chunks with a 30-token overlap, embeds them and stores them in ChromaDB.

- **Incremental.** Each file's SHA-256 hash is stored with its chunks. Unchanged files are skipped; changed files are re-chunked, and their old chunks are removed only after the new ones are written. Chunk IDs are derived from content, so re-ingesting the same text produces the same IDs.
- **One bad file does not stop the run.** Empty, unreadable or unparsable files are skipped and listed at the end, and the command exits with status 1. A failed update keeps the previously indexed version. Failed files are retried on the next run. Errors in the index itself still stop the run.
- **Embedding model changes are detected.** The index records which embedding model built it. If `RAG_EMBEDDING_MODEL_NAME`, or the stored vector size, no longer matches, ingestion rebuilds every embedding in a separate collection and swaps it in. A crash mid-rebuild leaves the old index usable, and the next start finishes the swap. The API refuses to search an index built with another model and returns HTTP 503 until the configured model matches.
- **Safe concurrent use.** All ChromaDB access goes through a cross-process file lock, because concurrent unlocked access corrupted reads in testing. A second lock refuses to start a second ingestion run while one is in progress.
- **A running API sees changes.** Every write records a new index version in a small file. Before each search, the API compares that version with the one it loaded, which costs one file read. When the version has changed, it reloads the BM25 index and reopens ChromaDB. No restart is needed after ingestion unless the embedding model changed.

## Verification

Each response separates the answer from how well it was verified:

| `verification_status` | Meaning |
|---|---|
| `VERIFIED` | Every citation refers to a supplied source and every claim is supported. `is_verified` is `true` only here. |
| `FAILED` | A citation is unknown (`[S9]`) or malformed (`[S1; S2]`, `[S1-S3]`), or a claim is contradicted or unsupported. |
| `UNAVAILABLE` | An answer was generated, but the grounding check could not run, for example because it timed out or returned invalid JSON. |
| `NOT_APPLICABLE` | The service abstained. |

Grouped citations such as `[S1, S2]` are split, and each ID is checked on its own. A malformed or unknown citation fails verification even if every claim is supported. A failure of the grounding check never counts as verified.

## Local setup

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/) 0.13 or later, and an Anthropic API key (create one in the [Claude Console](https://platform.claude.com/)).

```bash
git clone https://github.com/Sakshi-512/advanced-rag-engine.git
cd advanced-rag-engine
uv sync
cp .env.example .env
```

Set `RAG_LLM_API_KEY` in `.env`. Every other value has a working default. The index is stored in `data/chroma`, and the embedding and reranking models are downloaded from Hugging Face on first use.

```bash
uv run python scripts/ingest_documents.py
uv run uvicorn rag_engine.api.app:app --port 8000
```

`/ready` returns 200 once the models are loaded:

```bash
curl http://localhost:8000/ready
```

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the minimum age for a personal loan applicant?"}'
```

In development, `RAG_API_KEY` is optional. When it is set, add `-H "X-API-Key: <your key>"` to each query. `scripts/test_anthropic_connection.py` sends one real request to Claude to check your key, and is billed to your account.

## Docker

Compose runs with `RAG_ENVIRONMENT=production`, so `.env` must set both `RAG_LLM_API_KEY` and `RAG_API_KEY`:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"   # a value for RAG_API_KEY
docker compose build
docker compose run --rm api python scripts/ingest_documents.py
docker compose up -d
docker compose ps        # healthy once /ready returns 200
```

- **Secrets** come from `.env` at runtime. `.dockerignore` excludes `.env`, so it is never copied into the image.
- **Storage.** The index lives in the `chroma_data` volume and the models in the `huggingface_cache` volume, so both survive container rebuilds. `data/documents` is mounted read-only.
- **CPU-only PyTorch.** On Linux, including the image, PyTorch is installed from PyTorch's CPU-only index (see `[tool.uv.sources]` in `pyproject.toml`). PyPI's default Linux build adds several gigabytes of CUDA libraries that this service never uses.
- **User and health.** The container runs as an unprivileged `app` user. Its health check calls `/ready`, which allows up to 5 minutes for the first model download.
- **Restarts.** With `restart: unless-stopped`, a configuration error such as a missing key makes the container exit and keep restarting, with the reason in `docker compose logs`. If the models fail to load, the process keeps running and reports `failed` on `/ready`, so the container shows as unhealthy.
- **Re-ingesting.** Run the ingestion command again; the running API picks up the changes.

## API

| Method and path | Authentication | Description |
|---|---|---|
| `GET /health` | None | Liveness: returns 200 while the process runs. |
| `GET /ready` | None | Readiness: returns 200 with `ready`, or 503 with `starting` or `failed`. |
| `POST /query` | `X-API-Key`, when `RAG_API_KEY` is set | Body: `{"query": "..."}`, 1 to 10,000 characters. |

Interactive documentation is served at `/docs`.

| `/query` status | Cause |
|---|---|
| 200 | An answer or an abstention, with `verification_status` |
| 401 | Missing or wrong API key |
| 413 | Request body over 64 KB |
| 422 | Invalid body, such as an empty query or unknown fields |
| 429 | Rate limit exceeded; `Retry-After` gives the wait in seconds |
| 502 | Claude failed, or returned a truncated, refused or malformed answer |
| 503 | Models still loading, loading failed, or the index needs re-ingestion |
| 504 | Claude timed out |

**Authentication.** Clients send one shared key in the `X-API-Key` header, compared in constant time. It is required in production and optional in development, where a warning is logged when it is missing.

**Rate limiting.** Each client address gets 30 requests per 60 seconds by default, counted before the key is checked so that guessing keys is limited too. Counts are kept in memory per process. Behind a reverse proxy every request comes from the proxy's address, so limits would apply to all clients together.

**Logging.** Logs are JSON lines in production and readable text otherwise. Each request is logged with a request ID (also returned in the `X-Request-ID` header), method, path, status and duration. Query text, API keys and request headers are never logged.

## Configuration

All settings are environment variables with the `RAG_` prefix, read from `.env` when present.

| Variable | Default | Purpose |
|---|---|---|
| `RAG_ENVIRONMENT` | `development` | `production` requires `RAG_API_KEY` and writes JSON logs |
| `RAG_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `RAG_API_KEY` | unset | Key clients send in `X-API-Key` |
| `RAG_RATE_LIMIT_REQUESTS` | `30` | Requests per client per window; `0` disables |
| `RAG_RATE_LIMIT_WINDOW_SECONDS` | `60` | Length of the rate-limit window |
| `RAG_LLM_PROVIDER` | `anthropic` | The only supported provider; other values are rejected |
| `RAG_LLM_MODEL` | `claude-sonnet-5-5` | Claude model ID |
| `RAG_LLM_API_KEY` | unset, required | Anthropic API key |
| `RAG_LLM_MAX_TOKENS` | `16000` | Output limit, thinking included; a low value truncates answers |
| `RAG_LLM_TIMEOUT_SECONDS` | `60` | Timeout per Claude request |
| `RAG_LLM_MAX_RETRIES` | `2` | SDK retries for transient Claude errors |
| `RAG_LLM_REFUSAL_FALLBACK` | `true` | Let the API answer on a fallback model when the configured one declines |
| `RAG_EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Changing it requires running ingestion |
| `RAG_RERANKER_MODEL_NAME` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Changing it requires re-checking `RAG_RERANK_MIN_SCORE` |
| `RAG_RETRIEVAL_TOP_K` | `20` | Candidates from each retriever |
| `RAG_RERANK_TOP_K` | `5` | Chunks sent to Claude |
| `RAG_RERANK_MIN_SCORE` | `-6.0` | Relevance cutoff; empty disables it |
| `RAG_CHROMA_PERSIST_DIRECTORY` | `data/chroma` | Index location; Compose uses `/app/data/chroma` |
| `RAG_CHROMA_COLLECTION_NAME` | `knowledge_chunks` | ChromaDB collection |

## Tests and quality checks

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

The tests never call the Anthropic API or need credentials, and never read your `.env`. Claude is replaced by a fake HTTP transport under the real Anthropic SDK, so timeouts, HTTP errors, truncation and refusals go through the same code path as in production. The integration tests use the real embedding and reranking models, which are downloaded on the first run.

Coverage includes ingestion failures and retries, chunking, ChromaDB storage, dense and BM25 search, fusion, reranking and the relevance cutoff, generation and response parsing, citations, grounding, API authentication, rate limiting, readiness and logging. It also includes index refresh, embedding-model rebuilds, and concurrent queries while another process writes. One end-to-end test ingests the sample documents in a separate process and answers a question through the API.

## Benchmark results

```bash
uv run python scripts/benchmark_retrieval.py
```

The corpus is a small synthetic set of loan-policy documents: 8 files, 9 chunks and 24 hand-labelled questions (`data/evaluation/retrieval_dataset.json`).

| Strategy | MRR | Recall@5 | nDCG@5 |
|---|---:|---:|---:|
| Dense | 0.9181 | 0.9792 | 0.9190 |
| BM25 | 1.0000 | 1.0000 | 0.9894 |
| Hybrid (RRF) | 0.9514 | 1.0000 | 0.9486 |
| Hybrid + reranking | 1.0000 | 1.0000 | 0.9825 |

**Relevance cutoff.** The script also runs 20 unrelated questions (`data/evaluation/abstention_dataset.json`). On this data:

- The lowest-scoring relevant chunk scored −2.01.
- The highest-scoring chunk for an unrelated question scored −9.73.

The default cutoff of −6.0 sits in that gap. It keeps every relevant chunk and evidence for all 24 answerable questions, and rejects all 20 unrelated questions. A test fails if either margin shrinks below 2.

The cutoff does not catch questions that are on topic but not covered, such as gold-loan rates. Those still reach Claude, which is instructed to abstain.

**What these numbers mean.** With 9 chunks, most strategies find the right chunk easily, so the results show that the pipeline and its evaluation work. They are not evidence of retrieval quality on real document collections. The cutoff is specific to the reranker model and was chosen on the same small dataset it is tested on.

## Limitations

- Only evaluated on a 9-chunk synthetic corpus; real collections need their own labelled questions and a re-checked cutoff.
- Rate limits are in memory and per process, so they reset on restart and are not shared between replicas.
- A single shared API key, with no per-user accounts or key rotation.
- BM25 is rebuilt in memory from every chunk when the index changes, which suits small and medium collections.
- Every query makes two Claude calls (answer and grounding check), which doubles cost and latency.
- Only Anthropic Claude is supported as the language model.

## Project layout

```text
src/rag_engine/
├── api/          FastAPI app, authentication and rate limiting
├── chunking/     token and character chunkers
├── core/         settings and logging
├── embeddings/   sentence-transformer embeddings
├── evaluation/   grounding check, retrieval metrics and benchmarks
├── generation/   prompt, citation validation, pipeline and Claude provider
├── ingestion/    PDF, TXT and Markdown loaders and normalizer
├── reranking/    cross-encoder reranker
├── retrieval/    BM25, fusion, hybrid retriever and retrieval pipeline
├── schemas/      Pydantic models
└── vectorstore/  ChromaDB store, locking and index lifecycle
scripts/          ingestion, benchmark, chunk export and Claude connection check
data/documents/   sample corpus
data/evaluation/  labelled questions and benchmark results
```

## License

No open-source license has been added yet. All rights remain with the copyright holder unless a license is explicitly added.
