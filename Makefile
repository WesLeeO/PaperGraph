# Run `make` to see the commands.
.PHONY: help data setup serve db tables load embed psql down bench eval eval-parser compare check test-live format

help:
	@grep -E '^[a-z-]+:.*## ' Makefile | awk -F ':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

# --- Use it ---

data:  ## Download the arXiv papers from Kaggle (5 GB)
	test -f data/raw/arxiv-metadata-oai-snapshot.json || \
	uvx --with six kaggle datasets download -d Cornell-University/arxiv -p data/raw --unzip

setup:  ## Do everything: database, papers, LLM, embeddings (FROM_YEAR=2026)
	ollama pull qwen3:8b
	$(MAKE) tables load embed

serve: db  ## Start the app at http://localhost:8080
	uv run --group embed uvicorn papergraph.api:app --port 8080

# --- The database ---
# "load: db" means: run `make db` first, then load.

db:  ## Start the database (the commands that need it do this for you)
	docker compose up -d --wait db

tables: db  ## Create the tables and indexes (schema.sql)
	uv run python -m papergraph.db

FROM_YEAR ?= 2026
load: db  ## Load the papers published since FROM_YEAR
	uv run python -m papergraph.load --from-year $(FROM_YEAR)

embed: db  ## Compute the missing embeddings (slow; can be stopped and continued)
	uv run --group embed python -m papergraph.embed

psql: db  ## Open a SQL shell
	docker compose exec db psql -U papergraph

down:  ## Stop the database (the data is kept)
	docker compose down

# --- Measure it ---

bench: db  ## Load and embed the LitSearch benchmark
	uv run --group bench python -m papergraph.evals.litsearch
	uv run --group embed python -m papergraph.embed bench_litsearch

RETRIEVER ?= hybrid
SPLIT ?= dev
eval: db  ## Score a search: RETRIEVER=bm25, dense or hybrid
	uv run --group embed python -m papergraph.evals.evaluate --retriever $(RETRIEVER) --split $(SPLIT)

compare:  ## Compare two runs: A=<folder> B=<folder>
	uv run python -m papergraph.evals.compare $(A) $(B)

eval-parser:  ## Score the LLM on 30 hand-labeled queries
	uv run python -m papergraph.evals.parser

# --- Check the code ---

check:  ## Style, types and tests (what CI runs)
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy
	uv run pytest

test-live: db  ## Tests with the real database and models
	LIVE=1 uv run --group embed pytest tests/test_live.py

format:  ## Fix the style
	uv run ruff check --fix .
	uv run ruff format .
