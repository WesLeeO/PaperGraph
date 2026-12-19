"""How good is a ranking? Each function scores one question: 0 is bad, 1 is perfect.

ranked: the ids a search returned, best first.   relevant: the ids of the right answers.
"""

import math

import numpy as np


def recall(ranked: list[str], relevant: set[str], k: int) -> float:
    """The share of the right answers that are in the first k results."""
    return len(relevant & set(ranked[:k])) / len(relevant)


def mrr(ranked: list[str], relevant: set[str]) -> float:
    """1 / the position of the first right answer (0 if there is none)."""
    for position, paper_id in enumerate(ranked, start=1):
        if paper_id in relevant:
            return 1 / position
    return 0.0


def ndcg(ranked: list[str], relevant: set[str], k: int) -> float:
    """Right answers count more near the top. Divided by the score of a perfect ranking."""

    def weight(position: int) -> float:
        return 1 / math.log2(position + 1)

    score = sum(weight(i) for i, p in enumerate(ranked[:k], start=1) if p in relevant)
    perfect = sum(weight(i) for i in range(1, min(len(relevant), k) + 1))
    return score / perfect


def confidence_interval(values: list[float]) -> tuple[float, float]:
    """Where the true average probably is (95%), given only these questions.

    Bootstrap: draw as many questions at random, with repeats, and take the average.
    Do it 10,000 times, and keep the middle 95% of the averages.
    """
    x = np.array(values)
    draws = np.random.default_rng(seed=0).integers(0, len(x), size=(10_000, len(x)))
    low, high = np.quantile(x[draws].mean(axis=1), [0.025, 0.975])
    return float(low), float(high)
