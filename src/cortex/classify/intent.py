"""Cheap rule-based query intent classifier (placeholder for Locus's classifier).

Must stay cheap: the gate decides plans from this, so it cannot cost more than
the retrieval it routes.
"""
from __future__ import annotations

INTENTS = ("factual", "relational", "conceptual", "synthesis", "ambiguous")

_SYNTHESIS = ("summar", "prep", "what do i need to know", "brief me", "catch me up", "overview of")
_RELATIONAL = ("who ", "who's", "works at", "founded", "invested", "advises", "report to", "which people")
_CONCEPTUAL = ("how ", "why ", "explain", "what is", "tell me about")


def classify(query: str) -> str:
    q = query.lower().strip()
    if any(k in q for k in _SYNTHESIS):
        return "synthesis"
    if any(k in q for k in _RELATIONAL):
        return "relational"
    if any(k in q for k in _CONCEPTUAL):
        return "conceptual"
    if 0 < len(q.split()) <= 4:
        return "factual"
    return "ambiguous"
