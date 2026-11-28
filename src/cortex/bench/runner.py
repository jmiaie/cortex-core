"""Run a router over a query set and aggregate metrics."""
from __future__ import annotations

from dataclasses import dataclass

from ..router.router import Router
from .metrics import mean, mrr, percentile, precision_at_k, recall_at_k
from .synthetic import BenchQuery


@dataclass
class BenchResult:
    n_queries: int
    precision_at_5: float
    recall_at_5: float
    mrr: float
    latency_ms_mean: float
    latency_ms_p95: float
    escalation_rate: float
    by_intent: dict  # intent -> dict of per-intent metrics

    def as_row(self) -> dict:
        return {
            "n": self.n_queries,
            "P@5": round(self.precision_at_5, 3),
            "R@5": round(self.recall_at_5, 3),
            "MRR": round(self.mrr, 3),
            "lat_ms_mean": round(self.latency_ms_mean, 2),
            "lat_ms_p95": round(self.latency_ms_p95, 2),
            "esc_rate": round(self.escalation_rate, 3),
        }


def run(router: Router, queries: list[BenchQuery], k: int = 5) -> BenchResult:
    p_all, r_all, m_all, l_all = [], [], [], []
    esc = 0
    per_intent: dict[str, dict[str, list[float]]] = {}

    for q in queries:
        resp = router.recall(q.query, limit=k)
        returned = [x.origin for x in resp.results]
        p = precision_at_k(returned, q.expected_origins, k)
        r = recall_at_k(returned, q.expected_origins, k)
        m = mrr(returned, q.expected_origins)
        p_all.append(p); r_all.append(r); m_all.append(m); l_all.append(resp.latency_ms)
        if resp.escalated:
            esc += 1
        bucket = per_intent.setdefault(q.intent, {"P": [], "R": [], "MRR": [], "lat": []})
        bucket["P"].append(p); bucket["R"].append(r); bucket["MRR"].append(m); bucket["lat"].append(resp.latency_ms)

    by_intent = {
        intent: {
            "n": len(b["P"]),
            "P@5": round(mean(b["P"]), 3),
            "R@5": round(mean(b["R"]), 3),
            "MRR": round(mean(b["MRR"]), 3),
            "lat_ms_mean": round(mean(b["lat"]), 2),
        }
        for intent, b in per_intent.items()
    }

    return BenchResult(
        n_queries=len(queries),
        precision_at_5=mean(p_all),
        recall_at_5=mean(r_all),
        mrr=mean(m_all),
        latency_ms_mean=mean(l_all),
        latency_ms_p95=percentile(l_all, 95),
        escalation_rate=esc / len(queries) if queries else 0.0,
        by_intent=by_intent,
    )
