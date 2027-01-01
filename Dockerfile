
FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    HF_HOME=/home/app/.cache/huggingface \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Created before the dependencies are installed: a recursive chown afterwards would
# store a second copy of every installed file in a new layer. The installed code stays
# owned by root, so the app user can write only to its data and model cache.
RUN useradd --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /app/data/chroma /home/app/.cache/huggingface \
    && chown app:app /app/data /app/data/chroma \
    && chown -R app:app /home/app

COPY pyproject.toml uv.lock README.md ./

RUN uv sync --frozen --no-dev --no-install-project

COPY src/ ./src/
COPY scripts/ ./scripts/

RUN uv sync --frozen --no-dev

USER app

EXPOSE 8000

# The application logs each request itself, without query text or headers.
CMD ["uvicorn", "rag_engine.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
