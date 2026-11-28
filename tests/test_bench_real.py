"""Real-engine bench profile. The end-to-end tests need both Locus and OMPA
(`pip install -r requirements-local-brains.txt`) and skip otherwise; the CLI
failure path runs everywhere."""
import pytest

from cortex.bench import make_corpus, make_queries
from cortex.bench import real
from cortex.bench.__main__ import main as bench_main
from cortex.bench.runner import run
from cortex.trust import DEFAULT_POLICY, Trust

_AVAILABLE = all(real.engines_available().values())
needs_engines = pytest.mark.skipif(not _AVAILABLE, reason="locus and ompa not both installed")


def test_vault_roundtrip_is_dependency_free(tmp_path):
    corpus = make_corpus(seed=0, n_people=4, n_companies=2)
    assert real.materialize_vault(corpus, tmp_path) == len(corpus)
    assert (tmp_path / "people" / "person000.md").read_text().startswith("person000 works at")
    q = real.vault_queries(make_queries(corpus, seed=0, per_intent=1))[0]
    assert all(o.endswith(".md") for o in q.expected_origins)


def test_cli_real_reports_missing_engines(monkeypatch, capsys):
    monkeypatch.setattr(real, "engines_available", lambda: {"locus": False, "ompa": True})
    assert bench_main(["--engines", "real", "--people", "4", "--companies", "2"]) == 1
    assert "locus not installed" in capsys.readouterr().err


@needs_engines
def test_real_engines_agree_on_origins(tmp_path):
    corpus = make_corpus(seed=0, n_people=10, n_companies=4)
    bench = real.RealBench(corpus, tmp_path)
    assert bench.index_stats["files"] == len(corpus)
    router = bench.build_router({})
    try:
        resp = router.recall("person003", gate="force_fanout")
    finally:
        router.close()
    origins = [r.origin for r in resp.results]
    assert {"people/person003.md", "kg/person003.md"} <= set(origins)
    # Both engines name the file identically, so they corroborate it...
    assert resp.corroboration["people/person003.md"] == ["locus", "ompa"]
    # ...and the origin resolves through the trust policy instead of defaulting.
    assert all(DEFAULT_POLICY.classify(o) is Trust.INTERNAL for o in origins)
    assert not any(b["rejected"] for b in resp.brain_outcomes)
    assert all(b["status"] == "ok" for b in resp.brain_outcomes)


@needs_engines
@pytest.mark.parametrize("single", ["locus", "ompa"])
def test_each_real_engine_retrieves_alone(tmp_path, single):
    corpus = make_corpus(seed=0, n_people=10, n_companies=4)
    queries = real.vault_queries(make_queries(corpus, seed=0, per_intent=3))
    bench = real.RealBench(corpus, tmp_path)
    router = bench.build_router({"gate": {"enabled": False, "fallback": f"single:{single}"}})
    try:
        result = run(router, queries)
    finally:
        router.close()
    factual = result.by_intent["factual"]
    assert factual["MRR"] == 1.0 and factual["R@5"] == 1.0


@needs_engines
def test_sweep_real_runs_all_configs(tmp_path):
    corpus = make_corpus(seed=0, n_people=8, n_companies=3)
    queries = make_queries(corpus, seed=0, per_intent=2)
    runs = real.sweep_real(corpus, queries, tmp_path)
    assert [r.name for r in runs] == list(real.REAL_CONFIGS)
    assert all(r.result.recall_at_5 > 0.5 for r in runs)


@needs_engines
def test_cli_real_prints_labelled_table(capsys):
    assert bench_main(["--engines", "both", "--people", "6", "--companies", "3"]) == 0
    out = capsys.readouterr().out
    assert "== STUB engines" in out and "== REAL engines: locus-rag" in out
    assert "single_locus" in out


@needs_engines
def test_real_configs_route_differently(tmp_path):
    # Accuracy is identical across configs on this corpus (docs/BENCH.md), so
    # check the routing itself: a sweep whose configs all did the same thing
    # would produce the same table.
    corpus = make_corpus(seed=0, n_people=8, n_companies=3)
    bench = real.RealBench(corpus, tmp_path)
    called, escalated = {}, {}
    for name, cfg in real.REAL_CONFIGS.items():
        router = bench.build_router(cfg)
        try:
            resp = router.recall("person003")
        finally:
            router.close()
        called[name], escalated[name] = sorted(resp.brains_called), resp.escalated
    assert called["single_locus"] == ["locus"]
    assert called["single_ompa"] == ["ompa"]
    assert called["gate_off"] == ["locus", "ompa"] and not escalated["gate_off"]
    assert called["never_escalate"] == ["locus"] and not escalated["never_escalate"]
    assert escalated["always_escalate"] and called["always_escalate"] == ["locus", "ompa"]
