"""Cost-benefit gate: decides which brains to call and whether to cross-reference.

Kept deliberately cheap (rules over features the classifier already produced); a
gate that costs more than the call it gates is a net loss.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import (COMPETENCE_BAR, DEFAULT_AUTHORITATIVE, DEFAULT_CHEAP_TIER,
                     GateConfig)

# Kept for importers of the old names: the defaults now live in
# `router.config`, where `GateConfig` uses them.
AUTHORITATIVE = DEFAULT_AUTHORITATIVE
CHEAP_TIER = DEFAULT_CHEAP_TIER


@dataclass
class Plan:
    mode: str  # "single" | "subset" | "fanout"
    brains: list[str]
    cross_reference: bool
    reason: str


class Gate:
    def __init__(self, config: GateConfig, competence: dict[str, dict[str, float]]):
        self.config = config
        self.competence = competence

    def plan(self, intent: str, available: list[str],
             override: str = "auto", now: float | None = None) -> Plan:
        if override == "off" or not self.config.active(now):
            return self._fallback(available, reason="gate disabled")
        if override == "force_fanout":
            return Plan("fanout", list(available), True, "forced fan-out")

        pick = self.config.authoritative.get(intent)
        if pick and pick in available and self._competent(pick, intent):
            return Plan("single", [pick], False, f"{pick} authoritative for {intent}")

        cheap = [b for b in available if b in self.config.cheap_tier] or available[:1]
        return Plan("subset", cheap, False, "cheap tier first; may escalate")

    def should_escalate(self, intent: str, margin: float,
                        accuracy_hint: str | None) -> bool:
        """`margin` is the first-tier confidence signal from
        `router.evidence.assess`, in [0, 1]; see `GateConfig` for how the
        thresholds read it."""
        if not self.config.active():
            return False
        if margin >= self.config.tau_high:
            return False
        if accuracy_hint == "high":
            return True
        return margin < self.config.tau_low

    def _competent(self, brain: str, intent: str) -> bool:
        return self.competence.get(brain, {}).get(intent, 0.0) >= COMPETENCE_BAR

    def _fallback(self, available: list[str], reason: str) -> Plan:
        if self.config.fallback.startswith("single:"):
            b = self.config.fallback.split(":", 1)[1]
            if b in available:
                return Plan("single", [b], False, f"{reason} (fallback single)")
        return Plan("fanout", list(available), True, f"{reason} (fallback fan-out)")
