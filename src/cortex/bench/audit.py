"""Two reports on the gate's escalate-or-stop decision.

`audit`: was each escalation decision worth it? For every query the gate
either stops at the first tier or escalates (calls the remaining brains and
cross-references). This runs both branches for every query and compares them
with what the gate chose:

  needed   escalating gives a better answer than the first tier alone
  missed   needed, and the gate did not escalate   (accuracy lost)
  wasted   the gate escalated, and it was not needed (calls spent for nothing)
  hurt     escalating gives a worse answer than the first tier alone

"Better" is more relevant results in the top k or a relevant result ranked
earlier, with neither getting worse. A gate that decides well keeps `missed`
and `wasted` both low; one that always or never escalates zeroes only one of
them. The audit only has something to say on a corpus where escalating
sometimes helps and sometimes does not.

`signal_quality`: does the gate's signal tell a right first-tier answer from
a wrong one? It needs no second brain. For each query it records the signal
and whether the first tier's top result is correct, then reports how well the
signal ranks right above wrong (AUC: 0.5 is chance, 1.0 is perfect) and, per
threshold, how many queries would stop at the first tier and how many of
those stops have a wrong top result.

`confidence_quality`: the same question for answers that were escalated. It
forces escalation on every query and scores the confidence reported with the
cross-referenced answer (`Response.raw_confidence`).

All use only the public API: the branches are produced by the same router
with the escalation thresholds pinned to their extremes.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..router.router import Router
from .ablation import ALWAYS_ESCALATE, NEVER_ESCALATE
from .metrics import mrr
from .synthetic import BenchQuery

_EPS = 1e-9


@dataclass
class EscalationAudit:
    n: int = 0
    escalated: int = 0
    needed: int = 0
    missed: int = 0
    wasted: int = 0
    hurt: int = 0
    # Per query: (query, gate_signal, escalated, needed, gate_decided).
    # `gate_decided` is False when the plan already cross-referenced, so there
    # was nothing left for the gate to decide.
    rows: list[tuple[str, float, bool, bool, bool]] = field(default_factory=list)

    def as_row(self) -> dict:
        return {"n": self.n, "escalated": self.escalated, "needed": self.needed,
                "missed": self.missed, "wasted": self.wasted, "hurt": self.hurt}

    def signals(self) -> list[float]:
        return [r[1] for r in self.rows]

    def by_threshold(self, taus: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
                     ) -> dict[float, tuple[int, int, int]]:
        """What each `tau_low` would have done with these queries:
        tau -> (escalated, missed, wasted). Derived from the recorded signal
        (escalate when signal < tau), for queries where the gate decided."""
        out = {}
        for tau in taus:
            esc = [(r[1] < tau, r[3]) for r in self.rows if r[4]]
            out[tau] = (sum(e for e, _ in esc),
                        sum(needed and not e for e, needed in esc),
                        sum(e and not needed for e, needed in esc))
        return out


def _quality(resp, expected: set[str], k: int) -> tuple[int, float]:
    returned = [r.origin for r in resp.results][:k]
    return sum(1 for o in returned if o in expected), mrr(returned, expected)


def _better(a: tuple[int, float], b: tuple[int, float]) -> bool:
    """More relevant hits or an earlier first hit, and neither one worse."""
    hits_up, hits_down = a[0] > b[0], a[0] < b[0]
    mrr_up, mrr_down = a[1] > b[1] + _EPS, a[1] < b[1] - _EPS
    return (hits_up or mrr_up) and not (hits_down or mrr_down)


def audit(make_router: Callable[[dict], Router], queries: list[BenchQuery],
          config: dict | None = None, k: int = 5) -> EscalationAudit:
    """`make_router(config)` builds a router over the same brains for a bench
    config; `config` is the one whose decisions are audited (default: the
    default gate)."""
    config = config or {}
    gate = dict(config.get("gate", {}))
    routers = {
        "gate": make_router(config),
        "first_tier": make_router({**config, "gate": {**gate, **NEVER_ESCALATE}}),
        "escalated": make_router({**config, "gate": {**gate, **ALWAYS_ESCALATE}}),
    }
    out = EscalationAudit()
    try:
        for q in queries:
            decided = routers["gate"].recall(q.query, limit=k)
            first = _quality(routers["first_tier"].recall(q.query, limit=k),
                             q.expected_origins, k)
            full = _quality(routers["escalated"].recall(q.query, limit=k),
                            q.expected_origins, k)
            needed, hurt = _better(full, first), _better(first, full)
            # A plan that already fans out and cross-references has nothing
            # left to escalate to; the gate made no decision there.
            escalated = bool(decided.escalated)
            out.n += 1
            out.escalated += escalated
            out.needed += needed
            out.missed += needed and not escalated
            out.wasted += escalated and not needed
            out.hurt += hurt
            out.rows.append((q.query, decided.gate_signal, escalated, needed,
                             not decided.plan.cross_reference))
    finally:
        for r in routers.values():
            r.close()
    return out


def render_audit(a: EscalationAudit) -> str:
    sig = a.signals()
    distinct = len({round(s, 4) for s in sig})
    spread = f"{min(sig):.2f}..{max(sig):.2f}" if sig else "n/a"
    lines = [f"escalated {a.escalated}/{a.n}   needed {a.needed}   "
             f"missed {a.missed}   wasted {a.wasted}   hurt {a.hurt}   "
             f"signal {spread} ({distinct} distinct values)",
             "  tau_low  escalated  missed  wasted"]
    for tau, (escalated, missed, wasted) in a.by_threshold().items():
        lines.append(f"  {tau:<7.2f}  {escalated:>9}  {missed:>6}  {wasted:>6}")
    return "\n".join(lines)


@dataclass
class SignalQuality:
    n: int = 0
    top_correct: int = 0
    auc: float = float("nan")
    distinct: int = 0
    # tau_low -> (queries that stop at the first tier, of those: top result wrong)
    stops: dict[float, tuple[int, int]] = field(default_factory=dict)
    # Per query: (query, label, signal, top result correct)
    rows: list[tuple[str, str, float, bool]] = field(default_factory=list)


def _auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def signal_quality(make_router: Callable[[dict], Router], queries: list[BenchQuery],
                   config: dict | None = None, k: int = 5,
                   taus: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
                   ) -> SignalQuality:
    """Queries with no expected origin (off-topic) count as never correct:
    stopping on them is always a wrong stop."""
    config = config or {}
    gate = dict(config.get("gate", {}))
    router = make_router({**config, "gate": {**gate, **NEVER_ESCALATE}})
    out = SignalQuality()
    try:
        for q in queries:
            resp = router.recall(q.query, limit=k)
            correct = bool(resp.results) and resp.results[0].origin in q.expected_origins
            out.rows.append((q.query, q.intent, resp.gate_signal, correct))
    finally:
        router.close()
    out.n = len(out.rows)
    out.top_correct = sum(r[3] for r in out.rows)
    out.auc = _auc([r[2] for r in out.rows if r[3]], [r[2] for r in out.rows if not r[3]])
    out.distinct = len({round(r[2], 4) for r in out.rows})
    for tau in taus:
        stopped = [r for r in out.rows if r[2] >= tau]
        out.stops[tau] = (len(stopped), sum(not r[3] for r in stopped))
    return out


def confidence_quality(make_router: Callable[[dict], Router], queries: list[BenchQuery],
                       config: dict | None = None, k: int = 5) -> SignalQuality:
    """How well the confidence reported after escalation ranks right answers
    above wrong ones. `rows` hold that confidence; `stops` is not used.

    Needs a config whose gate is enabled: with the gate switched off nothing
    escalates, whatever the thresholds."""
    config = config or {}
    gate = dict(config.get("gate", {}))
    router = make_router({**config, "gate": {**gate, **ALWAYS_ESCALATE}})
    out = SignalQuality()
    try:
        for q in queries:
            resp = router.recall(q.query, limit=k)
            correct = bool(resp.results) and resp.results[0].origin in q.expected_origins
            out.rows.append((q.query, q.intent, resp.raw_confidence, correct))
    finally:
        router.close()
    out.n = len(out.rows)
    out.top_correct = sum(r[3] for r in out.rows)
    out.auc = _auc([r[2] for r in out.rows if r[3]], [r[2] for r in out.rows if not r[3]])
    out.distinct = len({round(r[2], 4) for r in out.rows})
    return out


def render_confidence_quality(q: SignalQuality) -> str:
    auc = ("AUC n/a (no wrong answers to rank against)" if q.top_correct == q.n
           else "AUC n/a (no right answers)" if q.top_correct == 0
           else f"AUC {q.auc:.2f}")
    return (f"top result correct on {q.top_correct}/{q.n}   "
            f"confidence ranks right above wrong: {auc}   "
            f"{q.distinct} distinct values")


def render_signal_quality(q: SignalQuality) -> str:
    lines = [f"first tier's top result correct on {q.top_correct}/{q.n}   "
             f"signal ranks right above wrong: AUC {q.auc:.2f}   "
             f"{q.distinct} distinct values",
             "  tau_low  stop at first tier  of those, top result wrong"]
    for tau, (stopped, wrong) in q.stops.items():
        share = f"{stopped / q.n:.0%}" if q.n else "n/a"
        lines.append(f"  {tau:<7.2f}  {stopped:>4} ({share:>3})          {wrong}")
    return "\n".join(lines)
