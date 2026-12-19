"""The embedding model: turns a text into a vector of 1024 numbers.

Texts with similar meanings get vectors that are close together. Papers and queries
must use the same model, or their vectors can't be compared.
"""

from functools import lru_cache
from typing import Any

# What Qwen3 was trained to see before a query. Papers are embedded without it.
INSTRUCTION = (
    "Instruct: Given a research question, retrieve the titles and abstracts of "
    "papers that answer it\nQuery:"
)


@lru_cache  # load the model once, on first use
def load_model() -> Any:
    from sentence_transformers import SentenceTransformer  # slow import, not installed in CI

    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")  # uses the GPU if there is one
    model.max_seq_length = 512  # fits nearly every title + abstract
    return model


def encode_papers(texts: list[str]) -> Any:
    return load_model().encode(texts, batch_size=16, normalize_embeddings=True)


def encode_query(text: str) -> str:
    """The vector as text, the way Postgres reads it: '[0.1, 0.2, ...]'."""
    return str(load_model().encode(INSTRUCTION + text, normalize_embeddings=True).tolist())
