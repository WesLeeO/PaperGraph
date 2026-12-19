"""Compute the embeddings of the papers that have none yet. Run with `make embed`.

Slow (hours). You can stop it at any time: it continues where it left off.
It runs outside Docker, because Docker can't use a Mac's GPU.
"""

import sys

from pgvector.psycopg import register_vector

from papergraph.db import connect
from papergraph.encoder import encode_papers

# Newest first, so that a partial run already covers recent papers.
MISSING = """
SELECT p.id, p.title || E'\\n' || p.abstract
FROM papers p
WHERE NOT EXISTS (SELECT 1 FROM paper_embeddings_qwen3_0_6b e WHERE e.paper_id = p.id)
  AND p.title || p.abstract <> ''
ORDER BY p.published DESC, p.id
LIMIT 5000
"""
INSERT = "INSERT INTO paper_embeddings_qwen3_0_6b (paper_id, embedding) VALUES (%s, %s)"

# Makes the search fast. Built at the end: much quicker than updating it at every insert.
INDEX = """
CREATE INDEX IF NOT EXISTS paper_embeddings_qwen3_0_6b_hnsw_idx
ON paper_embeddings_qwen3_0_6b USING hnsw (embedding vector_cosine_ops)
"""


def embed(schema: str = "public") -> None:
    total = 0
    with connect(schema) as conn:
        register_vector(conn)  # lets psycopg send numpy arrays to Postgres
        while rows := conn.execute(MISSING).fetchall():
            vectors = encode_papers([text for _, text in rows])
            ids = [paper_id for paper_id, _ in rows]
            with conn.transaction():
                conn.cursor().executemany(INSERT, list(zip(ids, vectors, strict=True)))
            total += len(rows)
            print(f"{total:,} papers embedded", flush=True)
        conn.execute("SET maintenance_work_mem = '2GB'")  # the index is built in memory
        conn.execute(INDEX)


if __name__ == "__main__":
    embed(*sys.argv[1:])  # optional: the schema, e.g. bench_litsearch
