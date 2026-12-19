"""Score a search on the LitSearch questions. Run with `make eval RETRIEVER=hybrid`.

Writes reports/runs/<time>_<retriever>/: summary.json (averages) and per_query.jsonl
(every question, needed by `make compare`).

Use the dev questions to make choices, and the test questions only for final numbers.
"""

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from papergraph import retrieval
from papergraph.db import connect
from papergraph.evals.litsearch import REVISION, SCHEMA
from papergraph.evals.metrics import confidence_interval, mrr, ndcg, recall

RETRIEVERS = {"bm25": retrieval.bm25, "dense": retrieval.dense, "hybrid": retrieval.hybrid}

QUESTIONS = """
SELECT q.qid, q.text, array_agg(r.paper_id)
FROM eval_queries q JOIN eval_qrels r USING (qid)
WHERE q.split = %s
GROUP BY q.qid
ORDER BY q.qid
"""


def score(ranked: list[str], relevant: set[str]) -> dict[str, float]:
    return {
        "recall@10": recall(ranked, relevant, 10),
        "recall@100": recall(ranked, relevant, 100),
        "ndcg@10": ndcg(ranked, relevant, 10),
        "mrr": mrr(ranked, relevant),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retriever", choices=RETRIEVERS, default="hybrid")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()
    search = RETRIEVERS[args.retriever]

    results = []
    with connect(SCHEMA) as conn:
        search(conn, "warm up")  # load the model before measuring time
        for qid, text, relevant in conn.execute(QUESTIONS, [args.split]).fetchall():
            start = time.perf_counter()
            ranked = search(conn, text)
            ms = (time.perf_counter() - start) * 1000
            metrics = score(ranked, set(relevant))
            results.append({"qid": qid, "metrics": metrics, "latency_ms": ms, "ranked": ranked})

    summary = {
        "retriever": args.retriever,
        "split": args.split,
        "questions": len(results),
        "dataset": REVISION,
        # the commit that produced these numbers; "-dirty" = with uncommitted changes
        "git": subprocess.getoutput("git describe --always --dirty"),
        "median_ms": sorted(r["latency_ms"] for r in results)[len(results) // 2],
        "metrics": {},
    }
    print(f"{args.retriever}, {len(results)} {args.split} questions")
    for name in results[0]["metrics"]:
        values = [r["metrics"][name] for r in results]
        mean, (low, high) = sum(values) / len(values), confidence_interval(values)
        summary["metrics"][name] = {"mean": mean, "low": low, "high": high}
        print(f"  {name:<10} {mean:.3f}  [{low:.3f}, {high:.3f}]")
    print(f"  median     {summary['median_ms']:.0f} ms")

    folder = Path("reports/runs") / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{args.retriever}"
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (folder / "per_query.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    print(f"wrote {folder}")


if __name__ == "__main__":
    main()
