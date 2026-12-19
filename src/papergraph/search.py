"""The whole pipeline: text -> parsed query -> ranked ids -> papers."""

from datetime import date

import psycopg
from psycopg.rows import class_row
from pydantic import BaseModel

from papergraph.query import ParsedQuery, parse
from papergraph.retrieval import author_patterns, hybrid


class Paper(BaseModel):
    id: str
    title: str
    abstract: str
    authors: list[str]
    published: date
    venue: str | None
    venue_year: int | None


class SearchResponse(BaseModel):
    parsed: ParsedQuery
    papers: list[Paper]


PAPERS = """
SELECT p.id, p.title, p.abstract, p.published, p.venue, p.venue_year,
       ARRAY(SELECT name FROM paper_authors WHERE paper_id = p.id ORDER BY position) AS authors
FROM papers p
WHERE p.id = ANY(%s)
"""


def fetch_papers(conn: psycopg.Connection, ids: list[str]) -> list[Paper]:
    """The papers with these ids, in the same order (SQL returns them in any order)."""
    cursor = conn.cursor(row_factory=class_row(Paper))  # each row becomes a Paper
    papers = {paper.id: paper for paper in cursor.execute(PAPERS, [ids])}
    return [papers[i] for i in ids]


def search(conn: psycopg.Connection, text: str) -> SearchResponse:
    parsed = parse(text)
    filters = {
        "author": author_patterns(parsed.author) if parsed.author else None,
        "venues": parsed.venues or None,
        "year_from": parsed.year_from,
        "year_to": parsed.year_to,
    }
    # "papers by Yann LeCun" has no topic: rank the papers against the whole text.
    ids = hybrid(conn, parsed.topic or text, filters)
    return SearchResponse(parsed=parsed, papers=fetch_papers(conn, ids))
