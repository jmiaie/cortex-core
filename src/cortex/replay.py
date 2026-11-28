"""Counter-factual replay: re-run a persisted query stream through a new router.

The setup: you've been logging telemetry with `log_queries=True` so events
carry the raw query text. Later you want to know what *would have* happened
under a different gate config, a trained-vs-untrained bandit, an updated
calibrator, or a new brain in the stack — without re-running production
traffic live. Pipe the events through `replay(events, new_router)` and inspect
the deltas in latency, confidence, escalation, and brain selection.

Events without a logged query are skipped (no raw query → nothing to replay).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Iterable

from .router.router import Router
from .telemetry import EVENT_SCHEMA_VERSION, schema_versions


@dataclass
class Replayed:
    original: dict
    replayed: dict
    latency_delta_ms: float
    confidence_delta: float
    escalation_changed: bool


def replay(events: Iterable[dict], new_router: Router,
           limit_default: int = 5, *, allow_mixed: bool = False) -> list[Replayed]:
    """Events of different schema versions carry confidences that mean
    different things (`cortex.telemetry.EVENT_SCHEMA_VERSION`), so a set that
    mixes them is refused unless `allow_mixed`, and a set from an older version
    than this one replays with a warning: its confidence deltas compare
    different quantities."""
    events = list(events)
    versions = schema_versions(events)
    if len(versions) > 1 and not allow_mixed:
        raise ValueError(
            f"these events are of schema versions {sorted(versions)}, whose confidences mean "
            "different things; replay one version at a time, or pass allow_mixed=True")
    if versions and max(versions) < EVENT_SCHEMA_VERSION:
        warnings.warn(
            f"these events are of schema version {max(versions)}, this router writes "
            f"{EVENT_SCHEMA_VERSION}: confidence and gate-signal deltas compare different "
            "quantities (see cortex.telemetry.EVENT_SCHEMA_VERSION)", stacklevel=2)
    out: list[Replayed] = []
    for ev in events:
        query = ev.get("query")
        if not query:
            continue
        # Replay with the limit the caller asked for. The gate's signal reads
        # whether a brain filled its limit, so substituting the number of
        # results returned (which older events force us to guess from) would
        # make every list look cut off and change the escalation decision.
        limit_raw = ev.get("limit", ev.get("result_limit"))  # JSONL / SQLite name
        limit = limit_raw if isinstance(limit_raw, int) and limit_raw > 0 else limit_default
        resp = new_router.recall(query, limit=limit)
        replayed_record = {
            "intent": resp.intent,
            "confidence": resp.confidence,
            "raw_confidence": resp.raw_confidence,
            "gate_signal": resp.gate_signal,
            "escalated": resp.escalated,
            "brains_called": resp.brains_called,
            "latency_ms": resp.latency_ms,
            "result_count": len(resp.results),
        }
        out.append(Replayed(
            original=dict(ev),
            replayed=replayed_record,
            latency_delta_ms=resp.latency_ms - float(ev.get("latency_ms") or 0.0),
            confidence_delta=resp.confidence - float(ev.get("confidence") or 0.0),
            escalation_changed=bool(resp.escalated) != bool(ev.get("escalated")),
        ))
    return out


@dataclass
class ReplaySummary:
    n: int
    mean_latency_delta_ms: float
    mean_confidence_delta: float
    escalation_changes: int
    escalation_rate_old: float
    escalation_rate_new: float
    plan_changes: int  # how many queries got a different plan_brains


def summarize(replayed: list[Replayed]) -> ReplaySummary:
    n = len(replayed)
    if n == 0:
        return ReplaySummary(0, 0.0, 0.0, 0, 0.0, 0.0, 0)
    mlat = sum(r.latency_delta_ms for r in replayed) / n
    mconf = sum(r.confidence_delta for r in replayed) / n
    esc_changes = sum(1 for r in replayed if r.escalation_changed)
    esc_old = sum(1 for r in replayed if r.original.get("escalated")) / n
    esc_new = sum(1 for r in replayed if r.replayed.get("escalated")) / n
    plan_changes = sum(
        1 for r in replayed
        if sorted(r.original.get("plan_brains") or [])
        != sorted(r.replayed.get("brains_called") or [])
    )
    return ReplaySummary(
        n=n, mean_latency_delta_ms=mlat, mean_confidence_delta=mconf,
        escalation_changes=esc_changes,
        escalation_rate_old=esc_old, escalation_rate_new=esc_new,
        plan_changes=plan_changes,
    )


def render_summary(s: ReplaySummary) -> str:
    return (
        f"replayed: {s.n} queries\n"
        f"  mean latency delta:    {s.mean_latency_delta_ms:+.2f} ms\n"
        f"  mean confidence delta: {s.mean_confidence_delta:+.3f}\n"
        f"  escalation rate:       {s.escalation_rate_old:.2f} -> {s.escalation_rate_new:.2f}"
        f"  ({s.escalation_changes} changed)\n"
        f"  plan changes:          {s.plan_changes}"
    )
