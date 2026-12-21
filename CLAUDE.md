# PaperGraph — search ML papers in plain language

Type a topic, author, venue or years in plain language and get ranked arXiv ML
papers. A local LLM parses the text into a fixed schema; filters and hybrid
retrieval do the rest.

**Keep it small.** On 2026-12-19 the owner asked for the simplest possible repo: the
agent, rerankers, other embedding models, YAML configs and rule-based parser were
removed. Don't add a layer, option or dependency without a measured need.

**The eval harness is the centerpiece.** Benchmarks with public ground truth are
used only for evaluation; they are not the product corpus. Every retrieval or
parsing change has to be justified by a measured, reproducible eval run.

The owner is learning AI engineering and DevOps. See "Working mode" below; it
matters.

## Working mode (read first)

**Claude writes the code for every milestone**, core modules included
(retrieval, metrics, stats), with tests. Changed from
"coach on the core" on 2026-11-03 at the owner's request.

Learning is still the goal, so after writing core logic, explain the concept,
the trade-offs and each non-obvious decision. When the owner writes code
themselves, fix only real bugs and keep their structure and style; suggest
refactors instead of applying them.

Always explain *why* for non-obvious DevOps choices (multi-stage builds,
healthchecks, layer caching, job scheduling). Learning DevOps is an explicit
goal.

## Product

`search.py::search` is the whole pipeline:

1. `query.parse`: the LLM rewrites the text as `ParsedQuery` (topic, author, venues,
   year_from, year_to). This is the only LLM call. If Ollama is off, the API answers 503.
2. `retrieval.hybrid`: BM25 + embeddings, merged with RRF. Author, venues and years are
   SQL conditions inside both searches. Without a topic, the whole text is the topic.
3. The top 100 papers are returned at once (no paging, no server-side state).

Cut on purpose: agents, reranking, explanations, recommendations, connection pool, SQL
migrations, settings files, loading options.

## Corpus

- **Scope: ML broadly.** Every arXiv paper with at least one of `cs.LG`,
  `stat.ML`, `cs.CL`, `cs.CV`, `cs.NE`, `cs.IR` (~581k papers in the
  Nov 2026 snapshot). Standalone `cs.AI` is excluded: it is mostly non-ML
  (logic, planning); ML papers in `cs.AI` are almost always cross-listed.
- **Source:** arXiv metadata snapshot from Kaggle (`Cornell-University/arxiv`)
  at `data/raw/arxiv-metadata-oai-snapshot.json`. JSON Lines, ~5 GB, ~3.2M
  papers: always stream it, never load it whole. Develop with `LIMIT`, then
  scale up; each scale-up needs a latency and recall check.
- **Venues** (the feature the owner cares most about). Preprints stay in the
  corpus; venue is a **filter** and a candidate **ranking signal**. Sources, in
  order of rollout:
  1. Regex over arXiv `comments`/`journal-ref` during ingest (12.3% coverage).
     Skip "submitted to", "under review" and workshop mentions.
  2. DBLP full XML dump, matched to arXiv papers by normalized title.
     Measure coverage and spot-check match precision by hand.
  3. Semantic Scholar, only if an API key is obtained (journals like *Nature*).
  Normalized venue names: `NeurIPS`, `ICML`, `ICLR`, `CVPR`, `ICCV`, `ECCV`,
  `ACL`, `EMNLP`, `NAACL`, `AAAI`, `IJCAI`, `KDD`, `SIGIR`, `TMLR`, `JMLR`,
  `Nature`, `Nature Machine Intelligence`.

## Evaluation

- **Search:** LitSearch (64,183 papers, 198 dev / 399 test questions, Postgres schema
  `bench_litsearch`): recall, nDCG@10, MRR. `make eval RETRIEVER=...`. The query parser is
  not involved.
- **Query parsing:** 30 hand-labeled queries, exact match on every field.
  `make eval-parser`. Labeled queries must never appear in the prompt.

Rules:
- Tune on dev only. **The test split is used only for final reported numbers.**
- Report bootstrap 95% CIs. Compare two searches with `make compare` (same questions,
  paired). A difference whose interval contains 0 is not a win.
- Every run writes `reports/runs/<time>_<retriever>/` with the commit, split, dataset
  revision, averages (summary.json) and per-question results (JSONL, gitignored).

## Stack

- Python 3.12, `uv`, `ruff` + `mypy` + `pytest`
- Postgres 16 with `pgvector` (embeddings, HNSW) and `pg_search` (BM25). One database.
- Embeddings: `Qwen/Qwen3-Embedding-0.6B`, on the host's GPU.
- LLM: `qwen3:8b` on Ollama, through LangChain's `ChatOllama.with_structured_output`
  (owner's preference). Ollama never shows that schema to the model, so it is also in the
  prompt.
- API: FastAPI, one static HTML page.

## Layout

```
src/papergraph/
  api.py         web server       index.html   the page
  search.py      the pipeline
  query.py       text -> ParsedQuery (LLM)
  retrieval.py   the two SQL searches, their filters, and the merge
  encoder.py     the embedding model
  db.py          connection       schema.sql   every table and index (one file, no migrations)
  load.py        arXiv file -> Postgres        venues.py   finds the venue in free text
  embed.py       computes the missing embeddings
  evals/         litsearch (loads it), metrics, evaluate, compare, parser
tests/           unit tests; test_live.py needs the database and models
deploy/          the server's compose file, Caddyfile and .env.example
data/            downloads and backups (gitignored)
reports/         past studies and eval runs
```

## Docker

`docker compose up` runs the whole app at http://localhost:8000, with Ollama running on the
host. Services: `db` (paradedb/paradedb: Postgres 16 + both extensions, healthcheck, named
volume) and `api` (multi-stage build, non-root user, CPU-only PyTorch). `api` reaches Ollama
at `host.docker.internal`; the embedding model is inside the image. After a code change:
`docker compose up --build`.

`deploy/` is the server version (e.g. AWS EC2): Caddy for HTTPS is the only open door,
plus an `ollama` container, `restart: unless-stopped` and secrets in `deploy/.env`.

Containers on macOS can't use the GPU, so develop and embed on the host: `make serve` (port
8080), `make embed`.

## Commands

Run `make` for the list. Most useful: `make setup`, `make serve`, `make check`,
`make test-live`, `make eval`, `make compare`, `make psql`.

CI (GitHub Actions) runs `make check`, then builds and starts the Docker services.

## Milestones

A milestone is done only when its eval or test evidence exists.

Done: infra, corpus ingest (581,162 papers, 12.3% with a venue), eval harness, hybrid
search (`reports/m4`, `reports/m4b`), reranking study (`reports/m5`, not used), LLM
query parsing.

Left:
1. Finish the Qwen3 embeddings of the full corpus (300k of 581k on 2026-12-09, newest
   first; `make embed` resumes and then builds the HNSW index).
2. Final LitSearch numbers on the test split, once.
3. Faster query parsing (a smaller model), if it keeps its accuracy.
4. Venue coverage with DBLP title matching.

## Conventions

- Type hints everywhere. Small functions. Prefer plain SQL text over SQL assembled in Python.
- Before adding a check, an option or a fallback, ask whether the case really happens.
- LangChain is used for the LLM call only. Retrieval, evals and metrics stay hand-built.
- Claims in the README or REPORT must link to a run directory.
- Update the milestone checklist above as work lands.
