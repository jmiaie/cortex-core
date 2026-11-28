from pathlib import Path

import pytest

from cortex import load_bandit, save_bandit
from cortex.bench import make_corpus, make_queries
from cortex.bench.ablation import build_router
from cortex.bench.training import train_bandit
from cortex.learn import EpsilonGreedyBandit, LearnedGate
from cortex.policy_store import PersistentLearnedGate


def test_save_and_load_roundtrip_preserves_q_table(tmp_path: Path):
    b = EpsilonGreedyBandit(epsilon=0.2, seed=7)
    state = ("factual", ("locus",))
    for r in (0.5, 0.7, 0.9):
        b.update(state, "subset_cheap", r)
    b.update(state, "fanout", 0.4)
    p = tmp_path / "bandit.json"
    save_bandit(b, p)
    loaded = load_bandit(p)
    s = loaded.stats(state)
    assert s["subset_cheap"]["n"] == 3
    assert abs(s["subset_cheap"]["mean"] - 0.7) < 1e-9
    assert s["fanout"]["n"] == 1


def test_load_returns_fresh_bandit_when_path_missing(tmp_path: Path):
    p = tmp_path / "no.json"
    b = load_bandit(p)
    assert isinstance(b, EpsilonGreedyBandit)
    # Fresh bandit has no observations.
    assert b.stats(("any", ())) == {}


def test_unsupported_version_raises(tmp_path: Path):
    import json
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"version": 99, "bandit": {}}))
    with pytest.raises(ValueError):
        load_bandit(p)


def test_persistent_gate_flushes_on_threshold(tmp_path: Path):
    corpus = make_corpus(seed=0, n_people=8, n_companies=3)
    queries = make_queries(corpus, seed=0, per_intent=2)
    router = build_router(corpus, {})
    bandit = EpsilonGreedyBandit(epsilon=0.0, seed=0)
    gate = PersistentLearnedGate(LearnedGate(router.gate, bandit),
                                 path=tmp_path / "policy.json",
                                 flush_every=3)
    router.gate = gate
    # Run enough queries to trigger at least one flush.
    train_bandit(router, queries, epochs=1)
    assert (tmp_path / "policy.json").exists()
    # Load and confirm the persisted bandit has observations.
    loaded = load_bandit(tmp_path / "policy.json")
    has_obs = any(loaded.stats((q.intent, tuple(sorted(router.brains))))
                  for q in queries)
    assert has_obs
    router.close()


def test_persistent_gate_explicit_flush(tmp_path: Path):
    bandit = EpsilonGreedyBandit(seed=0)
    bandit.update(("factual", ("a",)), "fanout", 0.5)
    from cortex.router.config import GateConfig
    from cortex.router.gate import Gate
    base = Gate(GateConfig(), {})
    persistent = PersistentLearnedGate(LearnedGate(base, bandit),
                                       path=tmp_path / "p.json",
                                       flush_every=10_000)
    persistent.flush()
    assert (tmp_path / "p.json").exists()
