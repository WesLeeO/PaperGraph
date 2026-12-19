"""Load the LitSearch benchmark. Run with `make bench`.

64,183 papers and 597 questions, each with the papers that answer it. They go into the
same tables as the arXiv papers, but in their own Postgres schema, `bench_litsearch`.
https://huggingface.co/datasets/princeton-nlp/LitSearch
"""

import hashlib
import json
from pathlib import Path
from typing import Any

from papergraph.db import connect, create_tables
from papergraph.load import clean

SCHEMA = "bench_litsearch"
REVISION = "9573fb284a1026c998df47024b888a163f0f0e25"  # always the same version of the data

# Question id -> "dev" or "test". Fixed once: a question must never change sides.
SPLITS = json.loads(Path(__file__).with_name("litsearch_split.json").read_text())


def download(name: str, columns: list[str]) -> list[dict[str, Any]]:
    """Read only the columns we need: the files also hold every paper's full text."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    files = HfFileSystem()
    rows: list[dict[str, Any]] = []
    for path in files.glob(f"datasets/princeton-nlp/LitSearch@{REVISION}/{name}/*.parquet"):
        with files.open(path) as file:
            rows += pq.read_table(file, columns=columns).to_pylist()
    return rows


def question_id(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def main() -> None:
    papers = [
        (str(p["corpusid"]), clean(p["title"]), clean(p["abstract"] or ""))
        for p in download("corpus_clean", ["corpusid", "title", "abstract"])
    ]
    questions, answers = [], []
    known = {paper_id for paper_id, _, _ in papers}
    for q in download("query", ["query", "corpusids"]):
        text = clean(q["query"])
        qid = question_id(text)
        questions.append((qid, text, SPLITS[qid]))
        answers += [(qid, str(i)) for i in q["corpusids"] if str(i) in known]

    create_tables(SCHEMA)
    with connect(SCHEMA) as conn, conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO papers (id, title, abstract) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
            papers,
        )
        cursor.executemany(
            "INSERT INTO eval_queries (qid, text, split) VALUES (%s, %s, %s) "
            "ON CONFLICT DO NOTHING",
            questions,
        )
        cursor.executemany(
            "INSERT INTO eval_qrels (qid, paper_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
            answers,
        )
    print(f"{len(papers):,} papers, {len(questions)} questions")


if __name__ == "__main__":
    main()
