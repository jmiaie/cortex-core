"""Ablation sweep: compare router configurations on the same corpus + queries."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..router.config import GateConfig
from ..router.gate import Gate
from ..router.router import Router
from ..trust import Trust
from .runner import BenchResult, run
from .synthetic import BenchQuery, CorpusBrain, CorpusItem


@dataclass
class AblationRun:
    name: str
    config: dict
    result: BenchResult


def build_router(corpus: list[CorpusItem], config: dict) -> Router:
    """Build a router with the bench's three roles (vault/kg/docs)."""
    vault = CorpusBrain(
        corpus, name="vault", trust=Trust.INTERNAL, lineage="vault",
        competence={"factual": 0.9, "conceptual": 0.8, "relational": 0.4,
                    "synthesis": 0.3, "ambiguous": 0.6},
    )
    kg = CorpusBrain(
        corpus, name="kg", trust=Trust.INTERNAL, lineage="kg",
        competence={"relational": 0.95, "factual": 0.5, "conceptual": 0.3,
                    "synthesis": 0.4, "ambiguous": 0.5},
        origin_prefix="kg/",
    )
    docs = CorpusBrain(
        corpus, name="docs", trust=Trust.INTERNAL, lineage="docs",
        competence={"conceptual": 0.9, "synthesis": 0.85, "factual": 0.5,
                    "relational": 0.3, "ambiguous": 0.5},
        origin_prefix="docs/",
    )
    brains = {"vault": vault, "kg": kg, "docs": docs}
    gate_cfg = GateConfig.from_dict(config.get("gate", {}))
    competence = {n: dict(b.competence) for n, b in brains.items()}
    gate = Gate(gate_cfg, competence)
    return Router(brains, gate=gate, timeout_s=config.get("timeout_s", 5.0))


# Thresholds above the signal's maximum of 1.0, so every query escalates
# (a threshold of exactly 1.0 lets a signal of 1.0 through).
ALWAYS_ESCALATE = {"tau_high": 2.0, "tau_low": 2.0}
NEVER_ESCALATE = {"tau_high": 0.0, "tau_low": 0.0}

DEFAULT_CONFIGS: dict[str, dict] = {
    "gate_auto":           {"gate": {}},
    "gate_off":            {"gate": {"enabled": False, "fallback": "fanout_all"}},
    "gate_off_single":     {"gate": {"enabled": False, "fallback": "single:vault"}},
    "always_escalate":     {"gate": ALWAYS_ESCALATE},
    "never_escalate":      {"gate": NEVER_ESCALATE},
}


def sweep(corpus: list[CorpusItem], queries: list[BenchQuery],
          configs: dict[str, dict] | None = None,
          router_factory: Callable[[list[CorpusItem], dict], Router] | None = None,
          ) -> list[AblationRun]:
    """Run every config over the same queries. `router_factory` swaps the
    brain stack (default: the three stub `CorpusBrain`s from `build_router`)."""
    configs = configs or DEFAULT_CONFIGS
    router_factory = router_factory or build_router
    runs: list[AblationRun] = []
    for name, cfg in configs.items():
        router = router_factory(corpus, cfg)
        try:
            result = run(router, queries)
        finally:
            router.close()
        runs.append(AblationRun(name=name, config=cfg, result=result))
    return runs


def render_table(runs: list[AblationRun]) -> str:
    if not runs:
        return "(no runs)"
    cols = ["config", "n", "P@5", "R@5", "MRR", "lat_ms_mean", "lat_ms_p95", "esc_rate"]
    widths = {c: max(len(c), max(len(_fmt(r, c)) for r in runs)) for c in cols}
    header = "  ".join(c.ljust(widths[c]) for c in cols)
    sep = "  ".join("-" * widths[c] for c in cols)
    lines = [header, sep]
    for r in runs:
        lines.append("  ".join(_fmt(r, c).ljust(widths[c]) for c in cols))
    return "\n".join(lines)


def _fmt(r: AblationRun, col: str) -> str:
    if col == "config":
        return r.name
    row = r.result.as_row()
    return str(row.get(col, ""))
