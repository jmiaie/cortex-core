"""Adapter for the consolidated Locus vectorless retrieval engine.

Stubbed with an in-memory corpus; wire to the real Locus retrieval pipeline here.
"""
from __future__ import annotations

from ..trust import Trust
from .base import Brain, Result

_CORPUS = [
    ("doc:alice", "Alice runs engineering at Acme, a series-B fintech.", "people/alice"),
    ("doc:pricing", "Sent the 500-seat tier pricing to Acme on April 25.", "notes/2026-04-25"),
    ("doc:mtb", "The MTB protocol routes memory across tiered brains.", "docs/mtb"),
]


class LocusBrain(Brain):
    name = "locus"
    trust = Trust.INTERNAL
    lineage = "vault"
    competence = {"factual": 0.9, "conceptual": 0.8, "relational": 0.4,
                  "synthesis": 0.3, "ambiguous": 0.6}

    def search(self, query: str, limit: int = 5) -> list[Result]:
        terms = query.lower().split()
        hits = []
        for id_, text, origin in _CORPUS:
            score = sum(1 for t in terms if t in text.lower())
            if score:
                hits.append(Result(id=id_, text=text, score=float(score), origin=origin))
        hits.sort(key=lambda r: r.score, reverse=True)
        return hits[:limit]
