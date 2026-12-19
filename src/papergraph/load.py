"""Load the arXiv papers into Postgres. Run with `make load [FROM_YEAR=2024]`."""

import argparse
import json
from collections.abc import Iterator
from email.utils import parsedate_to_datetime
from itertools import batched
from pathlib import Path
from typing import Any

import psycopg

from papergraph.db import connect
from papergraph.venues import find_venue

SNAPSHOT = Path("data/raw/arxiv-metadata-oai-snapshot.json")
ML_CATEGORIES = {"cs.LG", "stat.ML", "cs.CL", "cs.CV", "cs.NE", "cs.IR"}

# A paper that is already in the table is updated instead of inserted twice.
INSERT_PAPER = """
INSERT INTO papers (id, title, abstract, published, venue, venue_year)
VALUES (%(id)s, %(title)s, %(abstract)s, %(published)s, %(venue)s, %(venue_year)s)
ON CONFLICT (id) DO UPDATE SET
    title = EXCLUDED.title, abstract = EXCLUDED.abstract,
    venue = EXCLUDED.venue, venue_year = EXCLUDED.venue_year
"""
INSERT_AUTHOR = """
INSERT INTO paper_authors (paper_id, position, name) VALUES (%s, %s, %s)
ON CONFLICT DO NOTHING
"""


def clean(text: str) -> str:
    """Replace line breaks and repeated spaces by one space."""
    return " ".join(text.split())


def parse_paper(raw: dict[str, Any]) -> dict[str, Any] | None:
    """One line of the arXiv file as a row for `papers`. None if it isn't an ML paper."""
    if not ML_CATEGORIES.intersection(raw["categories"].split()):
        return None
    found = find_venue(raw["journal-ref"]) or find_venue(raw["comments"])
    venue, venue_year = found or (None, None)
    return {
        "id": raw["id"],
        "title": clean(raw["title"]),
        "abstract": clean(raw["abstract"]),
        "published": parsedate_to_datetime(raw["versions"][0]["created"]).date(),
        "venue": venue,
        "venue_year": venue_year,
        # arXiv gives [last name, first name, suffix such as "Jr"]
        "authors": [clean(f"{a[1]} {a[0]} {a[2]}") for a in raw["authors_parsed"]],
    }


def read_papers(path: Path, from_year: int) -> Iterator[dict[str, Any]]:
    """The file is 5 GB: read it one line (= one paper) at a time."""
    with path.open() as file:
        for line in file:
            paper = parse_paper(json.loads(line))
            if paper and paper["published"].year >= from_year:
                yield paper


def save(conn: psycopg.Connection, papers: tuple[dict[str, Any], ...]) -> None:
    authors = [(p["id"], i, name) for p in papers for i, name in enumerate(p["authors"])]
    with conn.transaction():  # all of these rows are saved, or none
        conn.cursor().executemany(INSERT_PAPER, papers)
        conn.cursor().executemany(INSERT_AUTHOR, authors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-year", type=int, default=0)
    from_year = parser.parse_args().from_year
    total = 0
    with connect() as conn:
        for papers in batched(read_papers(SNAPSHOT, from_year), 5000):
            save(conn, papers)
            total += len(papers)
            print(f"{total:,} papers", flush=True)
