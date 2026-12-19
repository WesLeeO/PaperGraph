"""Is run B really better than run A? Run with `make compare A=<folder> B=<folder>`.

Compares the two runs question by question: some questions are hard for every search, and
looking at the differences removes that effect. If the interval contains 0, the
difference may be luck.
"""

import json
import sys
from pathlib import Path

from papergraph.evals.metrics import confidence_interval


def load(folder: str) -> dict[str, dict[str, float]]:
    lines = (Path(folder) / "per_query.jsonl").read_text().splitlines()
    return {row["qid"]: row["metrics"] for row in map(json.loads, lines)}


def verdict(low: float, high: float) -> str:
    if low > 0:
        return "B is better"
    if high < 0:
        return "A is better"
    return "no clear difference"


def main() -> None:
    a, b = load(sys.argv[1]), load(sys.argv[2])
    if a.keys() != b.keys():
        sys.exit("These runs did not answer the same questions.")
    for name in ["recall@10", "recall@100", "ndcg@10", "mrr"]:
        differences = [b[qid][name] - a[qid][name] for qid in a]
        mean, (low, high) = sum(differences) / len(a), confidence_interval(differences)
        print(f"{name:<10} {mean:+.3f}  [{low:+.3f}, {high:+.3f}]  {verdict(low, high)}")


if __name__ == "__main__":
    main()
