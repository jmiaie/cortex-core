"""Bootstrap a LearnedGate by running bench queries and feeding outcomes.

Reward = `precision_at_k - latency_lambda * latency_ms`. The accuracy proxy
is exact in bench (we know ground-truth origins); in deployment, swap in
whatever ground-truth signal you have — explicit user feedback, downstream
agent-task success, or post-hoc rater labels.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..learn.bandit import EpsilonGreedyBandit
from ..learn.gate import state_for
from ..router.router import Router
from .metrics import precision_at_k
from .synthetic import BenchQuery


@dataclass
class TrainResult:
    epochs: int
    queries_per_epoch: int
    total_steps: int
    final_mean_reward: float


def train_bandit(router: Router, queries: list[BenchQuery],
                 epochs: int = 5, k: int = 5,
                 latency_lambda: float = 0.001) -> TrainResult:
    """Run `queries` `epochs` times through `router` (whose gate must be a
    LearnedGate), updating the bandit with observed reward each step."""
    gate = router.gate
    # Duck-typed: any wrapper that mirrors LearnedGate's observe/last_action
    # surface works (PersistentLearnedGate, future per-tenant wrappers, etc.).
    if not (hasattr(gate, "observe") and hasattr(gate, "last_action")):
        raise TypeError(
            "train_bandit requires a gate exposing observe(...) and "
            "last_action(...) (e.g. LearnedGate or a wrapper around one)"
        )

    last_epoch_rewards: list[float] = []
    available = list(router.brains)
    for epoch in range(epochs):
        rewards: list[float] = []
        for q in queries:
            resp = router.recall(q.query, limit=k)
            action = gate.last_action(resp.intent, available) or "subset_cheap"
            returned = [r.origin for r in resp.results]
            p = precision_at_k(returned, q.expected_origins, k)
            reward = p - latency_lambda * resp.latency_ms
            gate.observe(resp.intent, available, action, reward)
            rewards.append(reward)
        last_epoch_rewards = rewards

    final_mean = sum(last_epoch_rewards) / len(last_epoch_rewards) if last_epoch_rewards else 0.0
    return TrainResult(
        epochs=epochs,
        queries_per_epoch=len(queries),
        total_steps=epochs * len(queries),
        final_mean_reward=final_mean,
    )


def best_actions(bandit: EpsilonGreedyBandit, intents: list[str],
                 available: list[str]) -> dict[str, tuple[str, float, int]]:
    """For each intent, report (best_action, mean_reward, observation_count)."""
    out: dict[str, tuple[str, float, int]] = {}
    for intent in intents:
        stats = bandit.stats(state_for(intent, available))
        if not stats:
            out[intent] = ("subset_cheap", 0.0, 0)
            continue
        # Choose the action with highest mean among those observed.
        observed = [(a, s["mean"], s["n"]) for a, s in stats.items() if s["n"] > 0]
        if not observed:
            out[intent] = ("subset_cheap", 0.0, 0)
        else:
            a, m, n = max(observed, key=lambda x: x[1])
            out[intent] = (a, m, n)
    return out
