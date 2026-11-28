"""Reciprocal Rank Fusion: rank-based, so heterogeneous backend scores fuse
without cross-backend calibration."""
from __future__ import annotations

from collections import defaultdict

from ..adapters.base import Result


def rrf(ranked_lists: list[list[Result]], k: int = 60) -> list[Result]:
    agg: dict[str, float] = defaultdict(float)
    best: dict[str, Result] = {}
    brains: dict[str, set] = defaultdict(set)
    for results in ranked_lists:
        seen: set[str] = set()
        rank = 0
        for r in results:
            key = r.origin or r.id
            prev = best.get(key)
            if prev is None or r.score > prev.score:
                best[key] = r
            if key in seen:
                # A list votes once per origin, at its best rank. Chunk-level
                # backends return several chunks of one document; summing them
                # would let a single brain outvote cross-brain agreement.
                continue
            seen.add(key)
            agg[key] += 1.0 / (k + rank)
            rank += 1
            if r.brain:
                brains[key].add(r.brain)
    fused: list[Result] = []
    for key, score in sorted(agg.items(), key=lambda kv: kv[1], reverse=True):
        r = best[key]
        r.metadata = {**r.metadata, "rrf_score": score, "brains": sorted(brains[key])}
        fused.append(r)
    return fused
