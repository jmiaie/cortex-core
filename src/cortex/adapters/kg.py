"""Adapter for the temporal knowledge graph (typed entity edges).

Stubbed with in-memory edges; wire to the consolidated Locus/OMPA KG here. Edge
results carry entity/value metadata so the consensus layer can detect conflicts.
"""
from __future__ import annotations

from ..trust import Trust
from .base import Brain, Result

_EDGES = [
    ("kg:alice-acme", "Alice — works_at — Acme", "kg/alice", {"entity": "Alice", "value": "Acme"}),
    ("kg:acme-fintech", "Acme — is_a — fintech", "kg/acme", {"entity": "Acme", "value": "fintech"}),
]


class KgBrain(Brain):
    name = "kg"
    trust = Trust.INTERNAL
    lineage = "kg"
    competence = {"relational": 0.95, "factual": 0.5, "conceptual": 0.3,
                  "synthesis": 0.4, "ambiguous": 0.5}

    def search(self, query: str, limit: int = 5) -> list[Result]:
        terms = query.lower().split()
        hits = []
        for id_, text, origin, meta in _EDGES:
            if any(t in text.lower() for t in terms):
                hits.append(Result(id=id_, text=text, score=1.0, origin=origin,
                                   metadata=dict(meta)))
        return hits[:limit]
