"""Real-engine bench profile: the same corpus and queries as the stub sweep,
served by the real Locus and OMPA engines instead of `CorpusBrain` stubs.

The corpus is written out as a markdown vault (one file per `CorpusItem`, at
`<origin>.md`), indexed into a Locus store, and opened as an OMPA vault. Both
engines then run behind `LocusEngineBrain` / `OmpaEngineBrain`.

Locus and OMPA are optional; `engines_available()` reports whether this
profile can run. Nothing here touches the network.

What the numbers mean: retrieval quality of the real engines *on the synthetic
corpus*. That corpus is tiny, templated and keyword-aligned, so these are a
check that the adapters and routing work end to end against real engines and a
like-for-like comparison with the stub rows. They are not a claim about
retrieval quality on real-world data.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from ..router.config import GateConfig
from ..router.gate import Gate
from ..router.router import Router
from .ablation import ALWAYS_ESCALATE, NEVER_ESCALATE
from .synthetic import BenchQuery, CorpusItem

VAULT_SUFFIX = ".md"

# Same shapes as ablation.DEFAULT_CONFIGS, with the single-brain baselines
# pointed at each real engine so "does routing beat one engine?" is answerable.
REAL_CONFIGS: dict[str, dict] = {
    "gate_auto":       {"gate": {}},
    "gate_off":        {"gate": {"enabled": False, "fallback": "fanout_all"}},
    "single_locus":    {"gate": {"enabled": False, "fallback": "single:locus"}},
    "single_ompa":     {"gate": {"enabled": False, "fallback": "single:ompa"}},
    "always_escalate": {"gate": ALWAYS_ESCALATE},
    "never_escalate":  {"gate": NEVER_ESCALATE},
}


def engines_available() -> dict[str, bool]:
    return {name: importlib.util.find_spec(name) is not None
            for name in ("locus", "ompa")}


def engine_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for label, dist in (("locus", "locus-rag"), ("ompa", "ompa")):
        try:
            out[label] = version(dist)
        except PackageNotFoundError:
            out[label] = "not installed"
    return out


def vault_origin(origin: str) -> str:
    """Origin a file-backed engine reports for a corpus item."""
    return origin + VAULT_SUFFIX


def materialize_vault(corpus: list[CorpusItem], vault: Path) -> int:
    """Write the corpus as markdown files under `vault`. Returns file count."""
    vault = Path(vault)
    for ci in corpus:
        path = vault / vault_origin(ci.origin)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(ci.text + "\n", encoding="utf-8")
    return len(corpus)


def vault_queries(queries: list[BenchQuery]) -> list[BenchQuery]:
    """Re-key expected origins to the file names the engines will report."""
    return [BenchQuery(query=q.query, intent=q.intent,
                       expected_origins={vault_origin(o) for o in q.expected_origins})
            for q in queries]


class RealBench:
    """A materialized vault plus a Locus index over it, reusable across
    router configurations. Build once per corpus, then `build_router(cfg)`."""

    def __init__(self, corpus: list[CorpusItem], workdir: str | Path):
        from locus import LocusEngine

        self.workdir = Path(workdir)
        self.vault = self.workdir / "vault"
        self.store = self.workdir / "locus-store"
        self.n_files = materialize_vault(corpus, self.vault)
        # Index before OMPA opens the vault: OMPA scaffolds its own folders
        # inside it, and the Locus index should hold the corpus only.
        self.index_stats = LocusEngine(store_path=str(self.store)).index(self.vault)

    def build_router(self, config: dict) -> Router:
        from ..adapters.locus_engine import LocusEngineBrain
        from ..adapters.ompa_engine import OmpaEngineBrain

        brains = {
            # use_cache=False: latency rows should measure retrieval, not
            # Locus's own result cache warmed by an earlier config.
            "locus": LocusEngineBrain(store_path=str(self.store), name="locus",
                                      origin_root=str(self.vault), use_cache=False),
            "ompa": OmpaEngineBrain(vault_path=str(self.vault), name="ompa"),
        }
        gate_cfg = GateConfig.from_dict(config.get("gate", {}))
        competence = {n: dict(b.competence) for n, b in brains.items()}
        # Each router gets fresh engine instances; touch both once so lazy
        # index loading is not billed to the first measured query.
        for b in brains.values():
            b.search("warmup", limit=1)
        return Router(brains, gate=Gate(gate_cfg, competence),
                      timeout_s=config.get("timeout_s", 5.0))


def sweep_real(corpus: list[CorpusItem], queries: list[BenchQuery],
               workdir: str | Path, configs: dict[str, dict] | None = None):
    from .ablation import sweep

    bench = RealBench(corpus, workdir)
    return sweep(corpus, vault_queries(queries), configs or REAL_CONFIGS,
                 router_factory=lambda _corpus, cfg: bench.build_router(cfg))

