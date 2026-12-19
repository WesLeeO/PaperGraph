"""The LLM query parser, with a fake model. Its accuracy: `make eval-parser`."""

from types import SimpleNamespace
from typing import Any, get_args

import pytest

from papergraph import query
from papergraph.evals.parser import CASES
from papergraph.query import ParsedQuery, Venue, parse
from papergraph.venues import PATTERNS


def fake_llm(monkeypatch: pytest.MonkeyPatch, reply: ParsedQuery) -> list[Any]:
    """Replace the model. The returned list collects the messages it receives."""
    received: list[Any] = []

    def invoke(messages: Any) -> ParsedQuery:
        received.append(messages)
        return reply.model_copy()

    monkeypatch.setattr(query, "llm", SimpleNamespace(invoke=invoke))
    parse.cache_clear()
    return received


def test_the_prompt_contains_the_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    received = fake_llm(monkeypatch, ParsedQuery(topic="x"))
    parse("x")
    assert "Venues written in the query." in str(received)


def test_invented_author_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_llm(monkeypatch, ParsedQuery(topic="capsules", author="Geoffrey Hinton"))
    assert parse("capsules").author is None
    assert parse("geoffrey hinton capsules").author == "Geoffrey Hinton"


def test_the_llm_knows_every_venue_in_the_database() -> None:
    assert set(get_args(Venue)) == {*PATTERNS, "ACL Findings", "EMNLP Findings", "NAACL Findings"}


def test_evaluated_queries_are_not_in_the_prompt() -> None:
    assert not [text for text in CASES if text in query.PROMPT]
