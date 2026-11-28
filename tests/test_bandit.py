from cortex.bench import make_corpus, make_queries
from cortex.bench.ablation import build_router
from cortex.bench.training import best_actions, train_bandit
from cortex.learn import EpsilonGreedyBandit, LearnedGate, action_for_plan
from cortex.learn.gate import actions_for
from cortex.router.gate import Plan


def test_epsilon_greedy_exploits_best_action_after_warmup():
    b = EpsilonGreedyBandit(epsilon=0.0, seed=0)
    state = ("factual", ("a", "b"))
    for _ in range(20):
        b.update(state, "fanout", 0.9)
        b.update(state, "subset_cheap", 0.1)
    chosen = [b.select(state, ["fanout", "subset_cheap"]) for _ in range(20)]
    assert chosen.count("fanout") > 18


def test_epsilon_zero_with_no_observations_still_picks():
    b = EpsilonGreedyBandit(epsilon=0.0, seed=1)
    chosen = b.select(("intent", ()), ["a", "b", "c"])
    assert chosen in {"a", "b", "c"}


def test_to_from_dict_roundtrip():
    b = EpsilonGreedyBandit(epsilon=0.2, seed=7)
    state = ("factual", ("locus",))
    b.update(state, "subset_cheap", 0.5)
    b.update(state, "subset_cheap", 0.7)
    b.update(state, "fanout", 0.4)
    d = b.to_dict()
    b2 = EpsilonGreedyBandit.from_dict(d)
    assert b2.stats(state)["subset_cheap"]["n"] == 2
    assert abs(b2.stats(state)["subset_cheap"]["mean"] - 0.6) < 1e-9


def test_action_for_plan_roundtrips():
    assert action_for_plan(Plan("single", ["kg"], False, "")) == "single:kg"
    assert action_for_plan(Plan("fanout", ["a", "b"], True, "")) == "fanout_cross_ref"
    assert action_for_plan(Plan("fanout", ["a"], False, "")) == "fanout"
    assert action_for_plan(Plan("subset", ["a"], False, "")) == "subset_cheap"


def test_learned_gate_defers_to_base_until_min_observations():
    corpus = make_corpus(seed=0, n_people=5, n_companies=2)
    base = build_router(corpus, {})
    bandit = EpsilonGreedyBandit(epsilon=0.0, seed=0)
    learned = LearnedGate(base.gate, bandit, min_observations=3)
    base.gate = learned
    resp = base.recall("Alice")
    # No bandit observations yet → base rule gate handled this. Plan reason
    # should NOT carry a bandit: prefix.
    assert not resp.plan.reason.startswith("bandit:")
    base.close()


def test_train_bandit_runs_and_returns_stats():
    corpus = make_corpus(seed=0, n_people=10, n_companies=3)
    queries = make_queries(corpus, seed=0, per_intent=3)
    router = build_router(corpus, {})
    bandit = EpsilonGreedyBandit(epsilon=0.2, seed=0)
    router.gate = LearnedGate(router.gate, bandit)
    result = train_bandit(router, queries, epochs=2)
    assert result.total_steps == 2 * len(queries)
    intents = sorted({q.intent for q in queries})
    available = list(router.brains)
    picks = best_actions(bandit, intents, available)
    # Every intent that appeared in training has a non-zero observation count.
    for intent in intents:
        assert picks[intent][2] > 0
    router.close()


def test_learned_gate_overrides_base_after_training():
    corpus = make_corpus(seed=0, n_people=10, n_companies=3)
    queries = make_queries(corpus, seed=0, per_intent=3)
    router = build_router(corpus, {})
    bandit = EpsilonGreedyBandit(epsilon=0.0, seed=0)
    router.gate = LearnedGate(router.gate, bandit)
    train_bandit(router, queries, epochs=3)
    # After observations exist, plans should carry the bandit: prefix.
    resp = router.recall("Alice")
    assert resp.plan.reason.startswith("bandit:")
    router.close()


def test_explicit_override_bypasses_bandit():
    corpus = make_corpus(seed=0, n_people=5, n_companies=2)
    router = build_router(corpus, {})
    bandit = EpsilonGreedyBandit(epsilon=0.0, seed=0)
    router.gate = LearnedGate(router.gate, bandit)
    resp = router.recall("Alice", gate="force_fanout")
    assert resp.plan.reason == "forced fan-out"
    router.close()


def test_actions_for_includes_all_singles_plus_fixed():
    a = actions_for(["x", "y"])
    assert "subset_cheap" in a and "fanout" in a and "fanout_cross_ref" in a
    assert "single:x" in a and "single:y" in a
