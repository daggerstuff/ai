# Pinned by digest (3.14-slim as of 2026-12-06) so the build is reproducible;
# bump the digest when the tag is intentionally moved.
FROM python:3.14-slim@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency resolution (pinned by digest for reproducibility)
COPY --from=ghcr.io/astral-sh/uv@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 /uv /bin/uv

# Run as a non-root user with a writable home (uv cache) and app directory.
RUN groupadd --system appuser \
    && useradd --system --create-home --gid appuser appuser

WORKDIR /app
RUN chown appuser:appuser /app

USER appuser

COPY --chown=appuser:appuser pyproject.toml uv.lock ./

RUN uv sync --frozen --no-install-project

COPY --chown=appuser:appuser ./ ./

CMD ["python", "-m", "pipelines.cli"]
