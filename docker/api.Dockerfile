# syntax=docker/dockerfile:1

# ---- Stage 1: build the virtualenv with uv ----
# Build tools and the uv cache live only in this stage; the final image just
# copies the finished .venv, so it stays small and has no build toolchain.
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.6.10 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Install dependencies BEFORE copying source code. Docker caches each layer, so
# editing a .py file reuses this (slow) layer; only lockfile changes rebuild it.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group embed --no-install-project

COPY src ./src
# --no-editable: COPY papergraph's code into .venv instead of linking to /app/src.
# Stage 2 only takes .venv, so a link would point to a src/ that isn't there.
# --mount=type=cache: uv's download cache lives on the host and is reused across
# builds, so rebuilds don't re-download packages. It is never saved into the image.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group embed --no-editable


# ---- Stage 2: download the embedding model (1.2 GB) ----
# In its own stage so that changing the code doesn't download it again: Docker reuses
# a stage's result as long as its instructions don't change.
FROM python:3.12-slim AS model
RUN pip install --no-cache-dir "huggingface_hub>=0.34,<1.0" \
 && hf download Qwen/Qwen3-Embedding-0.6B


# ---- Stage 3: minimal runtime image ----
FROM python:3.12-slim AS runtime

# Run as an unprivileged user: a compromised process can't write system files.
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --from=model --chown=app:app /root/.cache/huggingface /home/app/.cache/huggingface

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
USER app
EXPOSE 8000

# The slim image has no curl, so the healthcheck uses Python's stdlib.
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "papergraph.api:app", "--host", "0.0.0.0", "--port", "8000"]
