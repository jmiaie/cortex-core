"""First-tier evidence: the signal the gate uses to decide on escalation.

After the first tier of brains has answered, the router has to decide whether
that answer can stand or whether to call the remaining brains and
cross-reference. This module turns the first tier's results into one number in
[0, 1] for `Gate.should_escalate`.

How it is computed:

1. Each brain's scores are rescaled so its best hit is 1. Engines score on
   unrelated scales (BM25, cosine, term counts); only the shape of a brain's
   own score curve is comparable across engines.
2. A hit's *support* is its rescaled score times the brain's declared
   competence for the query's intent. A clear hit from a brain that is weak
   for this kind of query is weak evidence.
3. Brains that share a lineage are views of one corpus, so their hits are
   merged: an origin keeps the best support any of them gives it.
4. Within a lineage, the signal is the margin between the best-supported
   origin and its runner-up. When there is no second origin, the runner-up is
   the most an origin that was *not* returned could score: nothing if the
   brain had no further matches (its list is exhaustive), the lowest score it
   did return if its list was cut off at the limit.
5. Across lineages the signal is the largest margin. Brains over different
   corpora return different origins for the same question; that is the normal
   case, not disagreement, so a second brain's answer never lowers the first
   one's. Disagreement between brains shows up as a detected conflict.

So the signal is high for a clear winner from a competent brain and for a
competent brain's only match. It is low for near-ties, for a flat score curve,
for a brain that is weak for the intent, and for no results.

Three conditions set the signal to zero, whatever the margin, because the
first tier must not be accepted on its own. They hold at any threshold; only
switching the gate off, or a threshold of zero, bypasses them:

- some first-tier lineage's best origin is not first-party content (a trust
  tier less trusted than INTERNAL). Escalation is what brings in
  corroboration, so content an outsider can author must not be able to reach
  the top of an answer that is returned without it;
- a first-tier brain failed (error or timeout), so the first tier is not the
  coverage the plan asked for;
- the first tier's results contradict each other across sources
  (`consensus.detect_conflicts`). The router checks this only when the gate
  is about to stop, which is the only case where it can change the decision.

What rescaling hides is how strong the best match is in absolute terms: a
document that shares one word with an off-topic query, when it is the brain's
only match, has a rescaled score of 1 and gets the brain's full competence. So
the margin is scaled by the winner's *strength* (`Result.strength`, from the
brain or measured by the router for brains that match words; see
`fusion.strength`): the share of the query's terms it contains. Strength is at most 1 and scales only the final margin, so using it can lower
the decision signal and never raise it: no query that escalated without it
stops with it. (The number reported can differ the other way in one case: when
the first tier contradicts itself the signal is zeroed only if the gate would
otherwise stop, which strength can prevent, and both escalate.) A query worded
unlike the documents costs calls, and calls are exposure to escalation's own
failure mode (it makes the answer worse on about a tenth of natural queries,
with or without strength; the bench's extra escalations were not among them). Weighting every hit's support by its strength looked
better on queries that reuse the documents' words and was worse than not using
it on natural-language ones, where a runner-up with fewer matching words made
the winner look clearer than it was; it is not what this does. `bench` has the
measurements. A hit with no strength is not scaled. `use_strength=False`
(`GateConfig.use_match_strength`) switches it off.

It reads `score` as "higher is better, zero or below is no match"; a brain
whose scores are all unusable contributes no support. Engines whose scores sit
in a narrow band (cosine similarity around 0.8) produce small margins and
escalate almost always.

The previous signal was a margin over fused RRF scores. Those depend only on
rank, so it was 0.0164 for any first tier with two or more origins and 1.0 for
one, whatever the engines returned.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

from ..adapters.base import Result
from ..fusion.support import (DEFAULT_COMPETENCE, clamp, competence_for, origin_key,
                              strength_of, supports)

__all__ = ["DEFAULT_COMPETENCE", "Evidence", "NO_EVIDENCE", "TierResult", "assess",
           "contradicted"]


@dataclass(frozen=True)
class TierResult:
    """One first-tier brain's contribution."""
    brain: str
    results: list[Result]
    # True when the brain answered and returned fewer results than the limit,
    # i.e. it has no further matches to offer. False when its list was cut off
    # at the limit.
    exhaustive: bool
    # True when the brain did not answer (error, timeout). What it would have
    # returned is unknown.
    failed: bool = False


@dataclass(frozen=True)
class Evidence:
    confidence: float   # the gate's input, in [0, 1]
    origins: int        # distinct origins the first tier returned
    top_support: float  # support of the winning origin
    runner_up: float    # support of its runner-up (see module docstring)
    exhaustive: bool    # every first-tier brain had no further matches
    # Why the signal was set to zero although the margin was not:
    # "trust" | "failed" | "conflict", else "".
    limited_by: str = ""
    # The strength (`fusion.strength`) of the hit behind the winning origin:
    # 1.0 when the brain does not say or strength is not used.
    top_strength: float = 1.0

    def as_dict(self) -> dict:
        d = asdict(self)
        for k in ("confidence", "top_support", "runner_up", "top_strength"):
            d[k] = round(d[k], 4)
        return d


NO_EVIDENCE = Evidence(confidence=0.0, origins=0, top_support=0.0,
                       runner_up=0.0, exhaustive=False)


def assess(tier: list[TierResult], intent: str,
           competence: dict[str, dict[str, float]],
           lineage_of: dict[str, str] | None = None, *,
           first_party: Callable[[Result], bool] | None = None,
           use_strength: bool = True) -> Evidence:
    """`first_party(result)` says whether a result's content may be relied on
    without corroboration (None: every result may). `use_strength=False`
    ignores `Result.strength` (see `GateConfig.use_match_strength`)."""
    lineage_of = lineage_of or {}
    by_lineage: dict[str, list[TierResult]] = defaultdict(list)
    for t in tier:
        by_lineage[lineage_of.get(t.brain) or f"_brain:{t.brain}"].append(t)

    origins: set[str] = set()
    best = (0.0, 0.0, 0.0, 1.0)  # margin, top support, runner-up, top strength
    outsider_led = False
    for brains in by_lineage.values():
        support: dict[str, float] = {}
        behind: dict[str, float] = {}  # origin -> strength of the hit that gives its support
        outsider: set[str] = set()
        unseen = 0.0  # the most an origin this lineage did not return could score
        for t in brains:
            # Strength is not part of the support here (see the module
            # docstring): it scales the margin once the winner is known.
            values = supports(t.results, competence_for(competence, t.brain, intent))
            for r, value in zip(t.results, values):
                key = origin_key(r)
                if value >= support.get(key, 0.0):
                    support[key] = value
                    behind[key] = strength_of(r) if use_strength else 1.0
                if first_party is not None and not first_party(r):
                    outsider.add(key)
            if not t.exhaustive and values:
                unseen = max(unseen, min(values))
        origins.update(support)
        if not support:
            continue
        ranked = sorted(support.items(), key=lambda kv: kv[1], reverse=True)
        top_support = ranked[0][1]
        # Every origin tied for this lineage's best is at the top of what is
        # returned; one outsider among them is enough.
        if any(key in outsider for key, value in ranked if value == top_support):
            outsider_led = True
        runner_up = max(ranked[1][1] if len(ranked) > 1 else 0.0, unseen)
        # The margin says how clearly the winner stands out from the rest; the
        # winner's strength says how well it matches the query at all. A clear
        # winner that shares one word with the query is not good evidence.
        strength = behind.get(ranked[0][0], 1.0)
        margin = clamp(top_support - runner_up) * strength
        if margin > best[0] or not best[1]:
            best = (margin, top_support, runner_up, strength)

    if not origins:
        return NO_EVIDENCE
    confidence, top_support, runner_up, top_strength = best
    limited_by = ""
    if confidence > 0:
        if outsider_led:
            confidence, limited_by = 0.0, "trust"
        elif any(t.failed for t in tier):
            confidence, limited_by = 0.0, "failed"
    return Evidence(confidence=confidence, origins=len(origins),
                    top_support=top_support, runner_up=runner_up,
                    exhaustive=all(t.exhaustive for t in tier),
                    limited_by=limited_by, top_strength=top_strength)


def contradicted(evidence: Evidence) -> Evidence:
    """The evidence, zeroed because the first tier's results conflict."""
    if evidence.confidence <= 0:
        return evidence
    return replace(evidence, confidence=0.0, limited_by="conflict")
