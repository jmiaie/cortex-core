from cortex.bench import make_corpus, make_queries
from cortex.bench.ablation import DEFAULT_CONFIGS, build_router, render_table, sweep
from cortex.bench.metrics import mrr, percentile, precision_at_k, recall_at_k
from cortex.bench.runner import run


def test_metrics_basics():
    assert precision_at_k(["a", "b", "c"], {"a", "c"}, 3) > 0.6
    assert recall_at_k(["a"], {"a", "b"}, 5) == 0.5
    assert mrr(["x", "y", "a"], {"a"}) == 1 / 3
    assert percentile([1, 2, 3, 4, 5], 95) == 5


def test_synthetic_deterministic():
    c1 = make_corpus(seed=42, n_people=5, n_companies=2)
    c2 = make_corpus(seed=42, n_people=5, n_companies=2)
    assert [x.origin for x in c1] == [x.origin for x in c2]
    assert [x.text for x in c1] == [x.text for x in c2]


def test_runner_returns_sensible_metrics():
    corpus = make_corpus(seed=0, n_people=10, n_companies=4)
    queries = make_queries(corpus, seed=0, per_intent=3)
    router = build_router(corpus, {})
    try:
        result = run(router, queries)
    finally:
        router.close()
    assert result.n_queries == len(queries)
    assert 0.0 <= result.precision_at_5 <= 1.0
    assert 0.0 <= result.recall_at_5 <= 1.0
    assert result.latency_ms_mean >= 0
    # Synthetic corpus is well-aligned with the brain stack; we expect non-zero recall.
    assert result.recall_at_5 > 0.0
    assert result.by_intent  # per-intent breakdown populated


def test_sweep_runs_all_configs():
    corpus = make_corpus(seed=0, n_people=8, n_companies=3)
    queries = make_queries(corpus, seed=0, per_intent=2)
    runs = sweep(corpus, queries)
    assert {r.name for r in runs} == set(DEFAULT_CONFIGS)
    table = render_table(runs)
    assert "gate_auto" in table and "P@5" in table
