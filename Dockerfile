# RelRAG API - uv + Python 3.14
FROM ghcr.io/astral-sh/uv:python3.14-trixie-slim

WORKDIR /app

ENV UV_NO_DEV=1
ENV UV_LINK_MODE=copy

# Legacy .doc/.xls files are converted to OOXML before parsing.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libreoffice-nogui \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies first (better layer caching)
COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --no-editable

# Copy project and install
COPY src/ ./src/
COPY alembic/ ./alembic/
COPY alembic.ini ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-editable

ENV TIKTOKEN_CACHE_DIR=/app/tiktoken
RUN .venv/bin/python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH=/app/src
EXPOSE 8000

CMD ["uvicorn", "relrag.main:create_relrag_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
