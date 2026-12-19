"""Reading the arXiv file, and finding venues in its free text."""

from datetime import date
from typing import Any

import pytest

from papergraph.load import parse_paper
from papergraph.venues import find_venue

RAW: dict[str, Any] = {
    "id": "1706.03762",
    "title": "Attention Is All\n  You Need",
    "abstract": "  The dominant models\nare based on ...\n",
    "categories": "cs.CL cs.LG",
    "comments": "Accepted at NIPS 2017",
    "journal-ref": None,
    "authors_parsed": [["Vaswani", "Ashish", ""], ["King", "Martin Luther", "Jr"]],
    "versions": [
        {"version": "v1", "created": "Mon, 12 Jun 2017 17:57:34 GMT"},
        {"version": "v2", "created": "Mon, 19 Jun 2018 16:49:45 GMT"},
    ],
}


def test_parse_paper() -> None:
    assert parse_paper(RAW) == {
        "id": "1706.03762",
        "title": "Attention Is All You Need",
        "abstract": "The dominant models are based on ...",
        "published": date(2017, 6, 12),  # the first version
        "venue": "NeurIPS",
        "venue_year": 2017,
        "authors": ["Ashish Vaswani", "Martin Luther King Jr"],
    }


def test_other_fields_of_science_are_skipped() -> None:
    assert parse_paper(RAW | {"categories": "hep-ph"}) is None


@pytest.mark.parametrize(
    ("text", "venue"),
    [
        ("To appear at ICLR 2014", ("ICLR", 2014)),
        ("Accepted in CVPR'19. Code is available", ("CVPR", 2019)),
        ("Appeared at NIPS'98", ("NeurIPS", 1998)),
        ("International Conference on\n Machine Learning (ICML 2019)", ("ICML", 2019)),
        ("Accepted to Findings of EMNLP 2023", ("EMNLP Findings", 2023)),
        ("ICML 2021; extends our AAAI 2020 paper", ("ICML", 2021)),
        ("Published in Nature Machine Intelligence", ("Nature Machine Intelligence", None)),
        ("Journal of Machine Learning Research, 13(Aug): 2237--2278", ("JMLR", None)),
        # not accepted there, or not sure
        (None, None),
        ("12 pages, 5 figures", None),
        ("Submitted to CVPR 2017", None),
        ("Accepted at the ICLR 2019 SafeML Workshop", None),
        ("Published at SDProc @ ACL 2024", None),
        ("We compare against ICLR baselines", None),
        ("Published in Nature Communications", None),
        ("Conference on Parallel Problem Solving from Nature", None),
        ("Advances in Neural Information Processing Systems 23 (NIPS), 2038-2046", None),
    ],
)  # fmt: skip
def test_find_venue(text: str | None, venue: tuple[str, int | None] | None) -> None:
    assert find_venue(text) == venue
