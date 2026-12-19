"""The metrics, on rankings small enough to check by hand."""

import math

import pytest

from papergraph.evals.compare import verdict
from papergraph.evals.metrics import confidence_interval, mrr, ndcg, recall

RANKED = ["a", "b", "c", "d"]


def test_recall() -> None:
    assert recall(RANKED, {"a", "d"}, 2) == 0.5  # only "a" is in the first 2
    assert recall(RANKED, {"a", "d"}, 4) == 1


def test_mrr() -> None:
    assert mrr(RANKED, {"b", "d"}) == 1 / 2
    assert mrr(RANKED, {"z"}) == 0


def test_ndcg() -> None:
    assert ndcg(RANKED, {"a", "b"}, 10) == 1  # nothing could be ranked better
    assert ndcg(RANKED, {"b"}, 10) == pytest.approx(1 / math.log2(3))  # 2nd instead of 1st
    assert ndcg(RANKED, {"d"}, 3) == 0  # not in the first 3


def test_confidence_interval() -> None:
    values = [0.0, 1.0] * 50
    low, high = confidence_interval(values)
    assert 0.35 < low < 0.5 < high < 0.65
    assert confidence_interval(values) == (low, high)  # same input, same result


def test_verdict() -> None:
    assert verdict(0.01, 0.05) == "B is better"
    assert verdict(-0.05, -0.01) == "A is better"
    assert verdict(-0.01, 0.05) == "no clear difference"
