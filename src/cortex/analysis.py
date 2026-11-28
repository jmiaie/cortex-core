"""Telemetry analysis: aggregate persisted recall events into actionable views.

Operates on any iterable of event dicts (output of `telemetry.load_jsonl` or
`SqliteTelemetry.query` rows converted to dicts), so it doesn't care which
sink produced them.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from .telemetry import schema_versions


@dataclass
class IntentSummary:
    intent: str
    n: int
    escalation_rate: float
    mean_confidence: float
    mean_raw_confidence: float
    mean_latency_ms: float
    p95_latency_ms: float


@dataclass
class BrainSummary:
    brain: str
    calls: int
    ok: int
    timeouts: int
    errors: int
    rejected_results: int
    cached_hits: int
    mean_latency_ms: float


def summarize(events: Iterable[dict]) -> dict:
    events = list(events)
    versions = schema_versions(events)
    by_intent: dict[str, list[dict]] = defaultdict(list)
    brain_stats: dict[str, dict] = defaultdict(lambda: {
        "calls": 0, "ok": 0, "timeouts": 0, "errors": 0,
        "rejected_results": 0, "cached_hits": 0, "lat": [],
    })

    for ev in events:
        by_intent[ev.get("intent", "?")].append(ev)
        for o in ev.get("brain_outcomes", []) or []:
            s = brain_stats[o.get("brain", "?")]
            s["calls"] += 1
            status = o.get("status")
            if status == "ok":
                s["ok"] += 1
            elif status == "timeout":
                s["timeouts"] += 1
            elif status == "error":
                s["errors"] += 1
            elif status == "cached":
                s["cached_hits"] += 1
            s["rejected_results"] += int(o.get("rejected", 0) or 0)
            lat = o.get("latency_ms")
            if isinstance(lat, (int, float)):
                s["lat"].append(float(lat))

    intent_summaries = []
    for intent, evs in sorted(by_intent.items()):
        confs = [_safe_float(e.get("confidence")) for e in evs]
        raws = [_safe_float(e.get("raw_confidence")) for e in evs]
        lats = [_safe_float(e.get("latency_ms")) for e in evs]
        intent_summaries.append(IntentSummary(
            intent=intent,
            n=len(evs),
            escalation_rate=_mean([1.0 if e.get("escalated") else 0.0 for e in evs]),
            mean_confidence=_mean(confs),
            mean_raw_confidence=_mean(raws),
            mean_latency_ms=_mean(lats),
            p95_latency_ms=_percentile(lats, 95),
        ))

    brain_summaries = []
    for name, s in sorted(brain_stats.items()):
        brain_summaries.append(BrainSummary(
            brain=name, calls=s["calls"], ok=s["ok"],
            timeouts=s["timeouts"], errors=s["errors"],
            rejected_results=s["rejected_results"],
            cached_hits=s["cached_hits"],
            mean_latency_ms=_mean(s["lat"]),
        ))

    return {
        "total_events": len(events),
        "by_intent": intent_summaries,
        "by_brain": brain_summaries,
        "schema_versions": versions,
    }


def render_summary(summary: dict) -> str:
    lines = [f"events: {summary['total_events']}"]
    versions = summary.get("schema_versions") or {}
    if len(versions) > 1:
        lines.append("warning: events of schema versions "
                     + ", ".join(f"{v} ({n})" for v, n in versions.items())
                     + " are mixed; their confidences mean different things, so the "
                       "confidence columns below are not comparable")
    lines += ["", "by intent:"]
    for s in summary["by_intent"]:
        lines.append(
            f"  {s.intent:12} n={s.n:<4} esc={s.escalation_rate:.2f}"
            f"  conf={s.mean_confidence:.2f} raw={s.mean_raw_confidence:.2f}"
            f"  lat_mean={s.mean_latency_ms:.2f}ms lat_p95={s.p95_latency_ms:.2f}ms"
        )
    lines.append("")
    lines.append("by brain:")
    for b in summary["by_brain"]:
        lines.append(
            f"  {b.brain:12} calls={b.calls:<4} ok={b.ok} timeouts={b.timeouts}"
            f" errors={b.errors} rejected_results={b.rejected_results}"
            f" cached={b.cached_hits} lat_mean={b.mean_latency_ms:.2f}ms"
        )
    return "\n".join(lines)


def _safe_float(v) -> float:
    try:
        return float(v) if v is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]
