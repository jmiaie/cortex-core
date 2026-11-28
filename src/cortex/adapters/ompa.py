"""Adapter for the OMPA memory layer (vault / palace / lifecycle).

Stubbed with an in-memory corpus; wire to the real OMPA semantic store here.
"""
from __future__ import annotations

from ..trust import Trust
from .base import Brain, Result

_CORPUS = [
    ("mem:alice", "Alice leads the Acme engineering organization.", "people/alice"),
    ("mem:prep", "Prep for the Acme sync: pricing follow-up and security review.", "notes/acme-prep"),
    ("mem:mtb", "MTB unifies vault, palace, and graph memory.", "docs/mtb"),
]


class OmpaBrain(Brain):
    name = "ompa"
    trust = Trust.INTERNAL
    lineage = "vault"
    competence = {"factual": 0.6, "conceptual": 0.8, "relational": 0.5,
                  "synthesis": 0.9, "ambiguous": 0.7}

    def search(self, query: str, limit: int = 5) -> list[Result]:
        terms = query.lower().split()
        hits = []
        for id_, text, origin in _CORPUS:
            score = sum(1 for t in terms if t in text.lower())
            if score:
                hits.append(Result(id=id_, text=text, score=float(score), origin=origin))
        hits.sort(key=lambda r: r.score, reverse=True)
        return hits[:limit]
