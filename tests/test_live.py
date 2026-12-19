"""Real searches, with the database and the models. Run with `make test-live`."""

import os

import pytest

from papergraph.db import connect
from papergraph.retrieval import hybrid
from papergraph.search import Paper, search

pytestmark = pytest.mark.skipif("LIVE" not in os.environ, reason="run with `make test-live`")


def find(text: str) -> list[Paper]:
    with connect() as conn:
        return search(conn, text).papers


@pytest.mark.parametrize(
    "text", ["'; DROP TABLE papers; --", "a & b | !c (d", "the of and", "🤖 robots", "图神经网络"]
)
def test_strange_text_does_not_crash(text: str) -> None:
    with connect() as conn:
        assert len(hybrid(conn, text)) == 100


def test_topic_author_and_year() -> None:
    papers = find("world models by Yann LeCun since 2024")
    assert any("world model" in p.title.lower() for p in papers[:3])
    for p in papers:
        assert any("lecun" in a.lower() for a in p.authors)
        assert (p.venue_year or p.published.year) >= 2024


def test_topic_and_venue() -> None:
    papers = find("diffusion at ICLR 2024")
    assert len(papers) == 100
    assert all((p.venue, p.venue_year) == ("ICLR", 2024) for p in papers)


def test_author_without_a_topic() -> None:
    papers = find("papers by Yann LeCun")
    assert papers and all(any("lecun" in a.lower() for a in p.authors) for p in papers)


def test_unknown_author_finds_nothing() -> None:
    assert find("papers by Zebulon Quackenfish") == []
