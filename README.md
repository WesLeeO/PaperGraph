# PaperGraph

Search machine-learning papers from arXiv in plain language, on your own computer:
"world models by Yann LeCun since 2024", "contrastive learning at CVPR or ICCV".

```
"diffusion at ICLR 2024"
   │  query.py       a local LLM (Qwen3 8B) fills a fixed schema
   ▼
{topic: "diffusion", venues: ["ICLR"], year_from: 2024, year_to: 2024}
   │  retrieval.py   two SQL searches, by words and by meaning, with these filters,
   │                 merged into one ranking (Reciprocal Rank Fusion)
   ▼
top 100 papers
```

## Setup

You need [Docker](https://docs.docker.com/get-docker/),
[uv](https://docs.astral.sh/uv/getting-started/installation/),
[Ollama](https://ollama.com/download), `make`, 16 GB of RAM and 25 GB of free disk.

```bash
git clone https://github.com/WesLeeO/papergraph.git
cd papergraph
make data     # download the arXiv metadata from Kaggle (5 GB, no account needed)
make setup    # start the database, load the papers, get the LLM, compute embeddings
make serve    # open http://localhost:8080
```

`make setup` loads papers from 2026 on (~100k). For another start year, use
`make setup FROM_YEAR=2024`; for all 580k papers, `make setup FROM_YEAR=0`.

Embedding is the slow part: about 3 hours for 100k papers on Apple Silicon or an NVIDIA
GPU, much longer on a CPU. You can stop it and continue later with `make embed`.

## The database

One Postgres 16 holds everything. The
[ParadeDB image](https://hub.docker.com/r/paradedb/paradedb) adds two extensions, set up
in [`docker-compose.yml`](docker-compose.yml). Every table and index is in one file,
[`schema.sql`](src/papergraph/schema.sql):

| | [pg_search](https://github.com/paradedb/paradedb) | [pgvector](https://github.com/pgvector/pgvector) |
|---|---|---|
| Finds papers by | their words | their meaning |
| Score | BM25 | cosine distance between embeddings |
| Reads | `papers.title`, `papers.abstract` | `paper_embeddings_qwen3_0_6b.embedding` |
| Index | `USING paradedb`, updated automatically | `USING hnsw`, built at the end of `make embed` |
| Query | `WHERE title \|\|\| 'diffusion' ORDER BY pdb.score(id) DESC` | `ORDER BY embedding <=> query_vector` |

Run `make psql` for a SQL shell.

## Results

[LitSearch](https://huggingface.co/datasets/princeton-nlp/LitSearch) dev split, 198
questions, with bootstrap 95% confidence intervals:

| `make eval RETRIEVER=` | nDCG@10 | Recall@10 | Run |
|---|---|---|---|
| `bm25` | 0.452 [0.390, 0.514] | 0.570 | [run](reports/runs/20261219T153444Z_bm25/summary.json) |
| `dense` | 0.562 [0.503, 0.621] | 0.702 | [run](reports/runs/20261219T153725Z_dense/summary.json) |
| **`hybrid`** (used by the app) | 0.564 [0.504, 0.623] | 0.703 | [run](reports/runs/20261219T153501Z_hybrid/summary.json) |

The LLM parses 28 of 30 hand-labeled queries fully right (`make eval-parser`).

## Problems

| | |
|---|---|
| `make data` fails | Download it from [Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv) and unzip it into `data/raw/` |
| Port 5432 is taken | Stop your other Postgres, or change the port in `docker-compose.yml` and `src/papergraph/db.py` |
| "Ollama isn't running" | Run `ollama serve`, and `ollama pull qwen3:8b` if the LLM is missing |

`make` lists every command, `make check` runs the tests, and `make down` stops the
database. The design is in [`CLAUDE.md`](CLAUDE.md).

[MIT license](LICENSE). arXiv metadata is [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
