"""Ranking and the web API, without a database or models."""

from contextlib import nullcontext

import httpx
import pytest
from fastapi.testclient import TestClient

from papergraph import api
from papergraph.query import ParsedQuery
from papergraph.retrieval import author_patterns, merge
from papergraph.search import SearchResponse

client = TestClient(api.app)


def test_merge_prefers_papers_found_by_both_searches() -> None:
    assert merge(["a", "both"], ["b", "both"]) == ["both", "b", "a"]


@pytest.mark.parametrize(
    ("name", "patterns"),
    [
        ("Yann LeCun", ["yann% lecun", "y. lecun", "lecun yann"]),
        ("Y. LeCun", ["y% lecun"]),
        ("LeCun", ["% lecun"]),
        ("Ada de la Cruz", ["ada% de la cruz", "a. de la cruz", "de la cruz ada"]),
    ],
)  # fmt: skip
def test_author_patterns(name: str, patterns: list[str]) -> None:
    assert author_patterns(name) == patterns


def test_search_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "connect", nullcontext)
    reply = SearchResponse(parsed=ParsedQuery(topic="rag"), papers=[])
    monkeypatch.setattr(api, "search", lambda conn, text: reply)
    response = client.get("/api/search", params={"q": "rag"})
    assert response.json()["parsed"]["topic"] == "rag"


def test_ollama_off_gives_a_503_that_says_what_to_do(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(conn: object, text: str) -> None:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(api, "connect", nullcontext)
    monkeypatch.setattr(api, "search", fail)
    response = client.get("/api/search", params={"q": "rag"})
    assert response.status_code == 503 and "ollama serve" in response.json()["detail"]


def test_empty_and_huge_queries_are_rejected() -> None:
    assert client.get("/api/search").status_code == 422
    assert client.get("/api/search", params={"q": "x" * 501}).status_code == 422


def test_page() -> None:
    assert "PaperGraph" in client.get("/").text
