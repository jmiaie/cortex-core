"""CLI: run the ablation sweep and the gate reports, and print them.

    python -m cortex.bench [--corpus synthetic|stdlib] [--engines stub|real|both]
                           [--seed N] [--people N] [--companies N]

Corpus:
  synthetic  (default) 58 templated one-line items; see `bench.synthetic`.
  stdlib     the Python standard library's docstrings, one document per
             module: real text with a known right answer per query; see
             `bench.stdlib_docs`.

Engines:
  stub   (default) in-memory term-count stand-ins; no optional deps.
  real   the real Locus and OMPA engines over the same corpus (requires both
         packages; see requirements-local-brains.txt).
  both   the two, one after the other.

For each it prints the config sweep (P@5 / R@5 / MRR / latency), then two
reports on the gate's escalate-or-stop decision from `bench.audit`.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Callable

from ..router.config import GateConfig
from ..router.gate import Gate
from ..router.router import Router
from . import stdlib_docs
from .ablation import DEFAULT_CONFIGS, build_router, render_table, sweep
from .audit import (audit, confidence_quality, render_audit, render_confidence_quality,
                    render_signal_quality, signal_quality)
from .synthetic import BenchQuery, CorpusBrain, CorpusItem, make_corpus, make_queries

# Shapes of the real stack (two brains over one vault), for running the
# stdlib corpus without the real engines installed.
_FLAT_COMPETENCE = {
    "locus": {"factual": 0.9, "conceptual": 0.85, "relational": 0.75,
              "synthesis": 0.6, "ambiguous": 0.7},
    "ompa": {"factual": 0.6, "conceptual": 0.85, "relational": 0.55,
             "synthesis": 0.95, "ambiguous": 0.75},
}


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--people", type=int, default=20,
                    help="synthetic corpus size (ignored for --corpus stdlib)")
    ap.add_argument("--companies", type=int, default=8,
                    help="synthetic corpus size (ignored for --corpus stdlib)")
    ap.add_argument("--corpus", choices=["synthetic", "stdlib"], default="synthetic",
                    help="synthetic: templated items (default). stdlib: real text.")
    ap.add_argument("--engines", choices=["stub", "real", "both"], default="stub",
                    help="stub: in-memory stand-ins (default). real: Locus + OMPA.")
    ap.add_argument("--queries", choices=["words", "natural"], default="words",
                    help="stdlib corpus only. words: drawn from the documents' own words "
                         "(default). natural: questions and noisy queries that do not reuse "
                         "their wording.")
    ap.add_argument("--no-match-strength", action="store_true",
                    help="real engines: do not let the gate use match strength "
                         "([gate] match_strength = false), for comparison.")


def build_flat_router(corpus: list[CorpusItem], config: dict) -> Router:
    """Two term-count stand-ins named like the real engines, both over the
    whole corpus."""
    brains = {
        name: CorpusBrain(corpus, name=name, lineage="vault", competence=competence)
        for name, competence in _FLAT_COMPETENCE.items()
    }
    gate = Gate(GateConfig.from_dict(config.get("gate", {})),
                {n: dict(b.competence) for n, b in brains.items()})
    return Router(brains, gate=gate, timeout_s=config.get("timeout_s", 5.0))


def _report(title: str, make_router: Callable[[dict], Router],
            configs: dict[str, dict], queries: list[BenchQuery]) -> None:
    # Queries with no right answer have no accuracy to measure and no
    # escalation that could help; they only enter the signal report.
    answerable = [q for q in queries if q.expected_origins]
    runs = sweep([], answerable, configs, router_factory=lambda _c, cfg: make_router(cfg))
    print(title)
    print(render_table(runs))
    print()
    print(f"per-intent breakdown ({runs[0].name}):")
    for intent, m in sorted(runs[0].result.by_intent.items()):
        print(f"  {intent:12} {m}")
    print()
    print(f"escalation audit ({runs[0].name}): {render_audit(audit(make_router, answerable))}")
    print()
    print("gate signal: " + render_signal_quality(signal_quality(make_router, queries)))
    print()
    print("after escalation: "
          + render_confidence_quality(confidence_quality(make_router, queries)))
    print()


def run_cli(args: argparse.Namespace) -> int:
    if args.corpus == "stdlib":
        corpus = stdlib_docs.make_corpus()
        queries = (stdlib_docs.make_natural_queries(corpus, seed=args.seed)
                   if args.queries == "natural"
                   else stdlib_docs.make_queries(corpus, seed=args.seed))
        kind = f"Python {sys.version_info.major}.{sys.version_info.minor} standard-library docstrings"
    else:
        corpus = make_corpus(seed=args.seed, n_people=args.people, n_companies=args.companies)
        queries = make_queries(corpus, seed=args.seed)
        kind = "synthetic"
    print(f"corpus: {len(corpus)} items ({kind})   queries: {len(queries)}\n")

    if args.no_match_strength and args.engines != "real":
        print("note: --no-match-strength applies to the real engines only; the stub engines "
              "do not measure strength.\n", file=sys.stderr)
    if args.engines in ("stub", "both"):
        if args.corpus == "stdlib":
            from .real import REAL_CONFIGS
            _report("== STUB engines: term-count stand-ins x2 (locus/ompa) ==",
                    lambda cfg: build_flat_router(corpus, cfg), REAL_CONFIGS, queries)
        else:
            _report("== STUB engines: in-memory CorpusBrain x3 (vault/kg/docs) ==",
                    lambda cfg: build_router(corpus, cfg), DEFAULT_CONFIGS, queries)

    if args.engines in ("real", "both"):
        from .real import (REAL_CONFIGS, RealBench, engine_versions,
                           engines_available, vault_queries)
        missing = [n for n, ok in engines_available().items() if not ok]
        if missing:
            print(f"real engines unavailable: {', '.join(missing)} not installed. "
                  "Run: pip install -r requirements-local-brains.txt",
                  file=sys.stderr)
            return 1
        v = engine_versions()
        with tempfile.TemporaryDirectory(prefix="cortex-bench-") as workdir:
            bench = RealBench(corpus, workdir)
            make = bench.build_router
            if args.no_match_strength:
                def make(cfg: dict, _build=bench.build_router) -> Router:   # noqa: F811
                    gate = {**cfg.get("gate", {}), "use_match_strength": False}
                    return _build({**cfg, "gate": gate})
            strength = "match strength off" if args.no_match_strength else "match strength on"
            _report(f"== REAL engines: locus-rag {v['locus']} + ompa {v['ompa']} ({strength}) ==",
                    make, REAL_CONFIGS, vault_queries(queries))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cortex.bench")
    add_arguments(ap)
    return run_cli(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
