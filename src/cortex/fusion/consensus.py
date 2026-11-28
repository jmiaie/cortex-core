"""Escalation-tier scorer: competence-weighted agreement across *independent*
brains, with claim-level conflict detection.

How an origin is scored:

  - Each brain's hit gives the origin a *support*: the hit's score rescaled to
    that brain's own best hit, times the brain's competence for the intent
    (`fusion.support`). Which brains found an origin matters, and so does how
    highly each of them scored it.
  - Brains sharing a `lineage` (e.g. two engines over the same vault) are not
    independent, so their supports are not added up. The origin gets the
    *best* support any of them gives it, plus `LINEAGE_AGREEMENT` (half) of the
    mean of what the others give it, a brain that did not return it counting
    as zero. Two engines ranking one document highly is evidence about
    retrieval even though it is not independent corroboration: without it
    the top result was always the more competent engine's own top hit. (It is
    a modest gain, measured: docs/BENCH.md, "Agreement within a lineage".
    Its cost is a document only one engine finds, which now ranks a little
    lower against one both found.) A lineage with one brain is unchanged.
  - Across lineages, supports aggregate as `max + alpha * log(1 + sum(others))`
    so additional truly-independent lineages add a bounded bonus. Brains of
    one lineage can add at most half of one support between them, however
    many there are. That is not nothing: consensus does not check trust, so
    a weak engine over the same content can lift an origin by up to half its
    own support, and an engine that answers with unrelated hits halves the
    bonus the others earn. Declare a lineage only for engines you would
    want heard.

Origins are ranked by that aggregate. Raw confidence is the margin between
the best-supported origin and its runner-up, clamped to [0, 1]. The Router
maps it through a Calibrator before surfacing it as a probability; see
`cortex.calibration`.

  - When a brain's list was cut off at the result limit, an origin it did not
    return could still get from it as much as the lowest one it did, and
    two cut-off brains of one lineage can both hide the same origin. The
    runner-up is at least the most such an origin could score (`_best_rival`),
    so a single result from `limit=1` is not a confident answer.
  - When the top origin is contradicted by another origin, the confidence is
    zero: the answer is contested, whatever the margin. Only a relation that
    holds one value at a time can be contradicted (see `contradicts`).

This is the same kind of quantity the gate reads before escalation
(`router.evidence`), but not the same number: the gate takes the largest
margin *within* any one lineage, because brains over different content are
complementary, while consensus has to put every origin into one ranking. Two
brains over different content that each have a clear winner give a high gate
signal and a consensus confidence near zero, since their winners tie for
first.

Before this, origins were scored only by *which* brains found them. Origins
found by the same brains tied, kept the first brain's order, and reported a
confidence of exactly 0.5.

Conflict detection runs over both KG-style metadata (entity/value/rel) and
regex-extracted text claims, so a conflict between a typed edge and a prose
note is surfaced rather than silently dropped.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass, field

from ..adapters.base import Result
from .support import clamp, competence_for, origin_key, supports


ALPHA = 0.5  # bonus weight for additional independent lineages
# Share of the other same-lineage brains' mean support added to the best one.
LINEAGE_AGREEMENT = 0.5


@dataclass
class Consensus:
    results: list[Result]
    confidence: float
    corroboration: dict[str, list[str]] = field(default_factory=dict)
    conflicts: list[dict] = field(default_factory=list)


# A name is at most 64 characters, and only the first MAX_CLAIM_TEXT of a
# passage is read. Unbounded names made the match quadratic: a 16 KB run like
# "a.a.a." held every thread for five seconds, and the text is written by
# whoever can write into a store.
_W = r"([A-Za-z][\w.-]{0,63})"
MAX_CLAIM_TEXT = 8000
_TEXT_RELATIONS: list[tuple[str, re.Pattern[str]]] = [
    ("works_at", re.compile(rf"\b{_W}\s+works[_ ]at\s+{_W}", re.I)),
    ("works_at", re.compile(rf"\b{_W}\s+--\s+works[_ ]at\s+--\s+{_W}", re.I)),
    ("founded", re.compile(rf"\b{_W}\s+founded\s+{_W}", re.I)),
    ("is_a", re.compile(rf"\b{_W}\s+is\s+(?:a|an)\s+{_W}", re.I)),
    ("invested_in", re.compile(rf"\b{_W}\s+invested\s+(?:in\s+)?{_W}", re.I)),
]


def cross_reference(
    ranked_lists: list[list[Result]],
    intent: str,
    competence: dict[str, dict[str, float]],
    lineage_of: dict[str, str] | None = None,
    cut_off: Collection[str] = (),
) -> Consensus:
    """`ranked_lists` holds one ranked list per brain. `cut_off` names the
    brains whose list was cut off at the result limit (they may have had
    more)."""
    lineage_of = lineage_of or {}
    by_origin: dict[str, list[Result]] = defaultdict(list)
    # origin -> lineage -> brain -> the best support that brain gives it
    per_lineage: dict[str, dict[str, dict[object, float]]] = defaultdict(
        lambda: defaultdict(dict))
    # lineage -> the brains of it that answered
    answered: dict[str, set] = defaultdict(set)
    # origin -> (support, result): the hit that represents the origin
    representative: dict[str, tuple[float, Result]] = {}
    # lineage -> cut-off brain -> the most an origin it did not return could
    # get from it: the lowest support it gave anything it did return
    hidden: dict[str, dict[object, float]] = defaultdict(dict)

    for index, results in enumerate(ranked_lists):
        if not results:
            continue
        # One list is one brain's ranking; rescale against that list's best.
        base = supports(results, 1.0)
        for r, share in zip(results, base):
            key = origin_key(r)
            by_origin[key].append(r)
            value = competence_for(competence, r.brain, intent) * share
            # Brains with no declared lineage are their own independent unit,
            # so unconfigured deployments don't collapse into one lineage.
            lineage = lineage_of.get(r.brain) or (
                f"_brain:{r.brain}" if r.brain else f"_list:{index}")
            brain = r.brain or index
            answered[lineage].add(brain)
            cell = per_lineage[key][lineage]
            if value >= cell.get(brain, 0.0):
                cell[brain] = value
            if key not in representative or value > representative[key][0]:
                representative[key] = (value, r)
            if r.brain in cut_off:
                hidden[lineage][brain] = min(hidden[lineage].get(brain, value), value)

    # Rank by aggregate support; ties keep the order origins were first seen.
    scored = sorted(
        ((combine_lineages([_within_lineage(list(by_brain.values()), len(answered[lineage]))
                            for lineage, by_brain in per_lineage[key].items()]),
          representative[key][1])
         for key in by_origin),
        key=lambda pair: pair[0], reverse=True,
    )
    corroboration = {key: sorted({r.brain for r in rs if r.brain})
                     for key, rs in by_origin.items()}
    conflicts = detect_conflicts(by_origin)

    confidence = _raw_confidence(scored, _best_rival(scored, per_lineage, answered, hidden))
    if scored and _contested(origin_key(scored[0][1]), conflicts):
        confidence = 0.0

    return Consensus(
        results=[r for _, r in scored],
        confidence=confidence,
        corroboration=corroboration,
        conflicts=conflicts,
    )


# Relations that hold one value at a time. Two sources giving different values
# for one of these contradict each other. The others the detector knows
# (`is_a`, `founded`, `invested_in`) hold many values at once: "X is a library"
# and "X is a wrapper" are both fine, so a difference there is not a
# contradiction. `_unspecified` is a typed entity -> value edge from a brain
# that named no relation; it is read as a single-valued fact.
SINGLE_VALUED_RELATIONS = frozenset({"works_at", "_unspecified"})


def contradicts(conflict: dict) -> bool:
    """Whether a detected conflict is one source contradicting another: a
    single-valued relation, with different values from different origins.
    `detect_conflicts` reports more than this (any relation; several values
    inside one document); only these are acted on."""
    if conflict.get("relation") not in SINGLE_VALUED_RELATIONS:
        return False
    return len(set().union(*conflict["origins_by_value"].values())) > 1


def _contested(origin: str, conflicts: list[dict]) -> bool:
    """Whether another source contradicts this origin."""
    return any(contradicts(c) and origin in set().union(*c["origins_by_value"].values())
               for c in conflicts)


def _within_lineage(values: list[float], brains: int) -> float:
    """One lineage's support for an origin: the best its brains give it, plus
    a share of the mean of the others (`brains` answered; those that did not
    return the origin count as zero)."""
    best = max(values)
    if brains <= 1:
        return best
    return best + LINEAGE_AGREEMENT * (sum(values) - best) / (brains - 1)


def combine_lineages(values: list[float]) -> float:
    """One value per independent lineage: the largest counts in full, the rest
    add a log-damped bonus."""
    if not values:
        return 0.0
    ordered = sorted(values, reverse=True)
    return ordered[0] + ALPHA * math.log(1.0 + sum(ordered[1:]))


def _best_rival(scored, per_lineage, answered, hidden) -> float:
    """The most any origin other than the top one could score once the lists
    that were cut off are read in full. A cut-off brain could give an origin it
    did not return up to its `hidden` value, and several brains of one lineage
    can hide the same origin, so the agreement bonus counts here too. Covers an
    origin nobody returned and a returned one that a cut-off brain left out."""
    if not hidden:
        return 0.0

    def most(seen: dict[str, dict[object, float]]) -> float:
        parts = []
        for lineage in set(seen) | set(hidden):
            values = dict(hidden.get(lineage, {}))
            values.update(seen.get(lineage, {}))
            parts.append(_within_lineage(list(values.values()), len(answered[lineage])))
        return combine_lineages(parts)

    return max([most({})] + [most(per_lineage[origin_key(r)]) for _, r in scored[1:]])


def _raw_confidence(scored: list[tuple[float, Result]], unseen: float = 0.0) -> float:
    """Margin between the best-supported origin and its runner-up, where the
    runner-up is at least what an origin no brain returned could score."""
    if not scored:
        return 0.0
    runner_up = max(scored[1][0] if len(scored) > 1 else 0.0, unseen)
    return clamp(scored[0][0] - runner_up)


_TRIM = ".,;:!?"


def extract_claims(text: str) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    text = text[:MAX_CLAIM_TEXT]
    for rel, p in _TEXT_RELATIONS:
        for m in p.finditer(text):
            entity = m.group(1).rstrip(_TRIM).lower()
            value = m.group(2).rstrip(_TRIM).lower()
            triple = (entity, rel, value)
            if triple not in seen:
                seen.add(triple)
                out.append(triple)
    return out


def detect_conflicts(by_origin: dict[str, list[Result]]) -> list[dict]:
    # (entity, relation) -> value -> set of origins
    claims: dict[tuple[str, str], dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set))
    for origin, rs in by_origin.items():
        for r in rs:
            entity = r.metadata.get("entity")
            value = r.metadata.get("value")
            rel = r.metadata.get("rel", "_unspecified")
            if entity and value is not None:
                claims[(str(entity).lower(), rel)][str(value).lower()].add(origin)
            for e, crel, v in extract_claims(r.text):
                claims[(e, crel)][v].add(origin)

    conflicts: list[dict] = []
    for (entity, rel), value_to_origins in claims.items():
        if len(value_to_origins) > 1:
            conflicts.append({
                "entity": entity,
                "relation": rel,
                "values": sorted(value_to_origins.keys()),
                "origins_by_value": {v: sorted(o) for v, o in value_to_origins.items()},
            })
    return conflicts
