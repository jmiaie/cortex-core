"""Epsilon-greedy contextual bandit.

State: any hashable; in practice `(intent, sorted_brain_tuple)`.
Action: a string label; in our router these are plan archetypes
        (`subset_cheap`, `fanout`, `fanout_cross_ref`, `single:<brain>`).

Reward is supplied by the trainer/observer — typically an accuracy proxy
(P@K) minus a latency cost. The bandit doesn't care about units, only that
higher = better.

Persistence: `to_dict` / `from_dict` round-trip — pair with JSON or SQLite
for cross-session learning.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Hashable, Iterable


@dataclass
class _Stat:
    n: int = 0
    mean: float = 0.0


@dataclass
class EpsilonGreedyBandit:
    epsilon: float = 0.1
    seed: int = 0
    # state -> action -> Stat
    _q: dict[Hashable, dict[str, _Stat]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(_Stat))
    )
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def select(self, state: Hashable, actions: Iterable[str]) -> str:
        actions = list(actions)
        if not actions:
            raise ValueError("no actions available")
        # Explore.
        if self._rng.random() < self.epsilon:
            return self._rng.choice(actions)
        # Exploit among observed actions; fall back to random over unobserved.
        observed = [(a, self._q[state][a].mean) for a in actions if self._q[state][a].n > 0]
        if not observed:
            return self._rng.choice(actions)
        # Tie-break randomly so the first action isn't preferred forever.
        best = max(o[1] for o in observed)
        ties = [a for a, m in observed if m == best]
        return self._rng.choice(ties)

    def update(self, state: Hashable, action: str, reward: float) -> None:
        s = self._q[state][action]
        s.n += 1
        s.mean += (reward - s.mean) / s.n

    def stats(self, state: Hashable) -> dict[str, dict]:
        return {a: {"n": st.n, "mean": st.mean} for a, st in self._q[state].items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "epsilon": self.epsilon,
            "seed": self.seed,
            "q": {
                _encode_state(k):
                {a: {"n": st.n, "mean": st.mean} for a, st in actions.items()}
                for k, actions in self._q.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EpsilonGreedyBandit":
        b = cls(epsilon=float(d.get("epsilon", 0.1)), seed=int(d.get("seed", 0)))
        for k, actions in d.get("q", {}).items():
            state = _decode_state(k)
            for a, st in actions.items():
                b._q[state][a] = _Stat(n=int(st["n"]), mean=float(st["mean"]))
        return b


def _encode_state(s: Hashable) -> str:
    return json.dumps(_tuples_to_lists(s))


def _decode_state(s: str) -> Hashable:
    return _lists_to_tuples(json.loads(s))


def _tuples_to_lists(x):
    if isinstance(x, tuple):
        return [_tuples_to_lists(v) for v in x]
    return x


def _lists_to_tuples(x):
    if isinstance(x, list):
        return tuple(_lists_to_tuples(v) for v in x)
    return x
