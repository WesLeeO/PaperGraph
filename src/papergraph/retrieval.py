"""Search in Postgres: by words (BM25), by meaning (embeddings), and both merged."""

from collections import defaultdict
from typing import Any

import psycopg

from papergraph.encoder import encode_query

# Conditions on a paper, shared by both searches. A filter that is NULL accepts every paper.
# A paper's year is its venue's year when known: ICLR 2025 papers are often on arXiv in 2024.
FILTERS = """
    (%(author)s::text[] IS NULL OR p.id = ANY(ARRAY(
        SELECT paper_id FROM paper_authors WHERE lower(name) LIKE ANY(%(author)s))))
AND (%(venues)s::text[] IS NULL OR p.venue = ANY(%(venues)s))
AND (%(year_from)s::int IS NULL
     OR coalesce(p.venue_year, extract(year FROM p.published)) >= %(year_from)s)
AND (%(year_to)s::int IS NULL
     OR coalesce(p.venue_year, extract(year FROM p.published)) <= %(year_to)s)
"""

# |||  means "contains at least one of these words"
BM25 = f"""
SELECT p.id
FROM papers p
WHERE (p.title ||| %(query)s OR p.abstract ||| %(query)s) AND {FILTERS}
ORDER BY pdb.score(p.id) DESC
LIMIT 100
"""

# <=>  is the distance between two vectors: the closest papers come first
DENSE = f"""
SELECT p.id
FROM paper_embeddings_qwen3_0_6b e
JOIN papers p ON p.id = e.paper_id
WHERE {FILTERS}
ORDER BY e.embedding <=> %(vector)s::vector
LIMIT 100
"""

Filters = dict[str, Any]
NO_FILTERS: Filters = {"author": None, "venues": None, "year_from": None, "year_to": None}


def author_patterns(name: str) -> list[str]:
    """The ways arXiv may write a name, as LIKE patterns (% = anything).

    'Yann LeCun' -> 'yann% lecun', 'y. lecun', 'lecun yann'
    """
    first, _, last = name.lower().partition(" ")
    if not last:  # 'LeCun'
        return [f"% {first}"]
    if len(first.strip(".")) == 1:  # 'Y. LeCun'
        return [f"{first[0]}% {last}"]
    return [f"{first}% {last}", f"{first[0]}. {last}", f"{last} {first}"]


def bm25(conn: psycopg.Connection, query: str, filters: Filters = NO_FILTERS) -> list[str]:
    """Ids of the 100 papers that best match the query's words."""
    return [row[0] for row in conn.execute(BM25, {**filters, "query": query})]


def dense(conn: psycopg.Connection, query: str, filters: Filters = NO_FILTERS) -> list[str]:
    """Ids of the 100 papers closest in meaning to the query."""
    return [row[0] for row in conn.execute(DENSE, {**filters, "vector": encode_query(query)})]


def merge(by_words: list[str], by_meaning: list[str]) -> list[str]:
    """Reciprocal Rank Fusion: each list gives a paper 1 / (60 + rank) points.

    Ranks, because BM25 scores and vector distances are on different scales. Meaning
    counts double: it is the better search on the benchmark.
    """
    points: dict[str, float] = defaultdict(float)
    for rank, paper_id in enumerate(by_words, start=1):
        points[paper_id] += 1 / (60 + rank)
    for rank, paper_id in enumerate(by_meaning, start=1):
        points[paper_id] += 2 / (60 + rank)
    return sorted(points, key=lambda paper_id: points[paper_id], reverse=True)[:100]


def hybrid(conn: psycopg.Connection, query: str, filters: Filters = NO_FILTERS) -> list[str]:
    return merge(bm25(conn, query, filters), dense(conn, query, filters))
