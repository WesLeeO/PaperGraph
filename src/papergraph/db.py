"""The connection to Postgres, and the creation of the tables (`make tables`)."""

import os
from pathlib import Path

# postgre sql adaptor for python.
import psycopg

URL = os.environ.get("DATABASE_URL", "postgresql://papergraph:papergraph@localhost:5432/papergraph")

# pgvector settings. ef_search: candidates the vector index looks at (more = more
# accurate). iterative_scan: look at more of them if the filters reject too many.
VECTOR_SETTINGS = "-c hnsw.ef_search=100 -c hnsw.iterative_scan=relaxed_order"


def connect(schema: str = "public") -> psycopg.Connection:
    """Open a connection. `schema` chooses the set of tables: `public` holds the arXiv
    papers, `bench_litsearch` holds the benchmark's papers in the same tables."""
    return psycopg.connect(
        URL, autocommit=True, options=f"{VECTOR_SETTINGS} -c search_path={schema},public"
    )


def create_tables(schema: str = "public") -> None:
    with connect(schema) as conn:
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        conn.execute(Path(__file__).with_name("schema.sql").read_text())


if __name__ == "__main__":
    create_tables()
