"""LearnedGate: bandit-driven plan selection that falls back to the rule gate.

Wraps a `Gate` (so it inherits config / authoritative-intent rules / escalation
thresholds) and overrides `plan` to consult an `EpsilonGreedyBandit`. The
trainer (or live telemetry observer) reports outcomes via
`learned_gate.observe(state, action, reward)`.
"""
from __future__ import annotations

from typing import Hashable

from ..router.gate import Gate, Plan
from .bandit import EpsilonGreedyBandit


def actions_for(available: list[str]) -> list[str]:
    """Action space for a given brain set."""
    fixed = ["subset_cheap", "fanout", "fanout_cross_ref"]
    singles = [f"single:{b}" for b in available]
    return fixed + singles


def action_for_plan(plan: Plan) -> str:
    """Reverse-map: what action label does this plan correspond to?"""
    if plan.mode == "single" and plan.brains:
        return f"single:{plan.brains[0]}"
    if plan.mode == "fanout":
        return "fanout_cross_ref" if plan.cross_reference else "fanout"
    return "subset_cheap"


def state_for(intent: str, available: list[str]) -> Hashable:
    return (intent, tuple(sorted(available)))


class LearnedGate:
    def __init__(self, base: Gate, bandit: EpsilonGreedyBandit,
                 min_observations: int = 0):
        self.base = base
        self.bandit = bandit
        # When non-zero, defer to the base gate until any action for the state
        # has been observed at least this many times — avoids exploring on
        # day-one with zero data.
        self.min_observations = min_observations
        self._last_action: dict[Hashable, str] = {}

    # ── Gate-compatible surface ──────────────────────────────────────────

    @property
    def competence(self) -> dict:
        return self.base.competence

    @property
    def config(self):
        return self.base.config

    def plan(self, intent: str, available: list[str],
             override: str = "auto", now: float | None = None) -> Plan:
        # Honor explicit overrides and disabled-gate fallback.
        if override != "auto" or not self.base.config.active(now):
            return self.base.plan(intent, available, override, now)

        state = state_for(intent, available)
        if self.min_observations:
            total = sum(s["n"] for s in self.bandit.stats(state).values())
            if total < self.min_observations:
                return self.base.plan(intent, available, override, now)

        action = self.bandit.select(state, actions_for(available))
        self._last_action[state] = action
        return self._action_to_plan(action, available, intent)

    def should_escalate(self, intent: str, margin: float,
                        accuracy_hint: str | None) -> bool:
        return self.base.should_escalate(intent, margin, accuracy_hint)

    # ── Learning interface ──────────────────────────────────────────────

    def observe(self, intent: str, available: list[str], action: str,
                reward: float) -> None:
        self.bandit.update(state_for(intent, available), action, reward)

    def last_action(self, intent: str, available: list[str]) -> str | None:
        return self._last_action.get(state_for(intent, available))

    # ── internals ────────────────────────────────────────────────────────

    def _action_to_plan(self, action: str, available: list[str],
                        intent: str) -> Plan:
        if action.startswith("single:"):
            b = action.split(":", 1)[1]
            if b in available:
                return Plan("single", [b], False, f"bandit:single:{b}")
            # Action refers to a brain that disappeared; fall through.
        if action == "fanout":
            return Plan("fanout", list(available), False, "bandit:fanout")
        if action == "fanout_cross_ref":
            return Plan("fanout", list(available), True, "bandit:fanout_cross_ref")
        # subset_cheap (default)
        cheap = [b for b in available if b in self.base.config.cheap_tier] or available[:1]
        return Plan("subset", cheap, False, "bandit:subset_cheap")
