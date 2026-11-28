"""Retrieval metrics. Origin-based (not text-based) for stable scoring."""
from __future__ import annotations


def precision_at_k(returned: list[str], expected: set[str], k: int) -> float:
    if k <= 0 or not returned:
        return 0.0
    top = returned[:k]
    hits = sum(1 for r in top if r in expected)
    return hits / len(top)


def recall_at_k(returned: list[str], expected: set[str], k: int) -> float:
    if not expected:
        return 0.0
    top = returned[:k]
    hits = sum(1 for r in top if r in expected)
    return hits / len(expected)


def mrr(returned: list[str], expected: set[str]) -> float:
    for i, r in enumerate(returned, 1):
        if r in expected:
            return 1.0 / i
    return 0.0


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]
