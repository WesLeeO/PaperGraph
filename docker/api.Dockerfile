# The web app, with the embedding model inside. docker-compose.yml builds it.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.6.10 /uv /usr/local/bin/uv 
# destination from source from uv image
WORKDIR /app

# Docker saves the result of each step, and on the next build reruns only from the
# first step whose files or instructions changed. So: what changes least goes first.

# 1. The embedding model (1.2 GB): never changes, so it's downloaded only once.
ENV HF_HOME=/models
RUN pip install --no-cache-dir "huggingface_hub>=0.34,<1.0" \
 && hf download Qwen/Qwen3-Embedding-0.6B
ENV HF_HUB_OFFLINE=1

# 2. The Python packages: change only when uv.lock changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --group embed --no-install-project

# 3. Your code: changes the most, so it comes last.
COPY src ./src
RUN uv sync --frozen --no-dev --group embed

# Don't run as root: someone who breaks into the app can't change the system.
RUN useradd --create-home app
USER app

CMD ["/app/.venv/bin/uvicorn", "papergraph.api:app", "--host", "0.0.0.0", "--port", "8000"]
