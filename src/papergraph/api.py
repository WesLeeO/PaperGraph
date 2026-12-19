"""The web server. Run with `make serve`, then open http://localhost:8080."""

from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from papergraph.db import connect
from papergraph.search import SearchResponse, search

app = FastAPI(title="PaperGraph")


@app.get("/")
def page() -> FileResponse:
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/api/search")
def api_search(q: Annotated[str, Query(min_length=1, max_length=500)]) -> SearchResponse:
    with connect() as conn:
        return search(conn, q)


@app.get("/health")
def health() -> str:
    """Docker and CI call this to know whether the app and the database work."""
    with connect() as conn:
        conn.execute("SELECT 1")
    return "ok"


@app.exception_handler(httpx.ConnectError)
def ollama_is_off(request: Request, error: httpx.ConnectError) -> JSONResponse:
    # 503: the request is fine, but something the app needs is not running.
    return JSONResponse({"detail": "Ollama isn't running: start it with `ollama serve`"}, 503)
