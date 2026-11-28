"""How much a brain's hit supports an origin.

One definition, used by the gate's first-tier signal (`router.evidence`) and
by consensus (`fusion.consensus`):

  support = the hit's score rescaled to the brain's own best hit
            x the brain's declared competence for the query's intent

Engines score on unrelated scales (BM25, cosine, term counts), so only the
shape of a brain's own score curve is comparable across engines. A clear hit
from a brain that is weak for this kind of query is weak evidence.

`score` is read as "higher is better; zero, negative or not a number is no
match". A list with no usable score says nothing, so its hits carry no
support.

`strength` (`Result.strength`, `fusion.strength`) is how strong the match is in
absolute terms, which rescaling hides: a document that shares one word with an
off-topic query, when it is the brain's only hit, has a rescaled score of 1.
The gate scales its margin by the winner's strength (`router.evidence`); it
is not part of a hit's support, and consensus ranking does not use it (it was
tried there and was worse on some kinds of query: docs/BENCH.md, "Match
strength"). A hit with no strength (the brain does not say) is not scaled;
anything `float()` accepts is clamped to [0, 1], and anything else (including a
value whose conversion raises) counts as zero, so a broken value costs a hit
its support rather than buying it more.
"""
from __future__ import annotations

import math

from ..adapters.base import Result

# Competence assumed for a brain that declares none for the intent.
DEFAULT_COMPETENCE = 0.5


def usable(score: object) -> float:
    try:
        s = float(score)  # type: ignore[arg-type]
    except Exception:    # a brain's value is its own code: whatever it raises
        return 0.0
    return s if math.isfinite(s) and s > 0 else 0.0


def clamp(x: object) -> float:
    try:
        v = float(x)  # type: ignore[arg-type]
    except Exception:    # a brain's value is its own code: whatever it raises
        return 0.0
    if not math.isfinite(v):
        return 0.0
    return max(0.0, min(1.0, v))


def competence_for(competence: dict[str, dict[str, float]], brain: str, intent: str) -> float:
    return clamp(competence.get(brain, {}).get(intent, DEFAULT_COMPETENCE))


def strength_of(r: Result) -> float:
    """The factor a hit's strength gives its support: 1 when the brain does
    not say, else its strength clamped to [0, 1] (0 for anything that is not a
    number)."""
    return 1.0 if r.strength is None else clamp(r.strength)


def supports(results: list[Result], competence: float) -> list[float]:
    """Support of each hit in one brain's ranked list, in the same order."""
    scores = [usable(r.score) for r in results]
    top = max(scores, default=0.0)
    if top <= 0:
        return [0.0] * len(results)
    return [competence * s / top for s in scores]


def origin_key(r: Result) -> str:
    """The string fusion joins results on."""
    return str(r.origin or r.id)
