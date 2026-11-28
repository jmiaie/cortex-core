"""Gate configuration: the cost-benefit policy plus the off/suspend controls."""
from __future__ import annotations

import time
from dataclasses import dataclass, field


# Competence at or above which the gate trusts one brain on its own for an
# intent. Also the default escalation threshold: the first tier has to give
# evidence at least as strong as a clean answer from a brain at this bar.
COMPETENCE_BAR = 0.6


# The gate refers to brains by the names they are registered under. These are
# the demo brains' names.
DEFAULT_CHEAP_TIER = ("locus", "kg")
DEFAULT_AUTHORITATIVE = {"relational": "kg", "synthesis": "ompa"}


@dataclass
class GateConfig:
    """`tau_low` and `tau_high` are thresholds on the first-tier confidence
    signal (`router.evidence`, in [0, 1]):

      signal <  tau_low             escalate
      tau_low <= signal < tau_high  escalate only when accuracy_hint="high"
      signal >= tau_high            never escalate

    The defaults lean towards escalating. `tau_low` is the gate's own
    competence bar. `tau_high = 1.0` means a request for high accuracy is
    always cross-referenced, except when the answering brain declares
    competence 1.0 for the intent (the signal never exceeds a brain's
    competence). `tau_low` is not fitted to traffic; tune it with
    `cortex bench`'s gate reports or `cortex.replay` on real telemetry.

    The signal is zero, so any threshold above zero escalates, when the first
    tier must not be accepted alone: outsider content at the top, a failed
    first-tier brain, or results that contradict each other.

    `use_match_strength` lets the signal see how strong a match is in absolute
    terms, for the brains that report it or declare their matching lexical
    (`Result.strength`, `Brain.match_strength`). It can only lower the signal,
    so switching it off makes the gate stop more often and spend fewer calls,
    and (the measurements say) stop wrongly on queries that are not about
    anything in the store. It affects the gate only, not how results are
    ranked, and with it off nothing is measured. It is one of the controls
    that make the gate's extra calls optional.
    """
    enabled: bool = True
    fallback: str = "fanout_all"  # or "single:<brain>"
    suspend_until: float | None = None  # epoch seconds; off until then
    weights: dict = field(default_factory=lambda: {"accuracy": 0.7, "latency": 0.3})
    tau_high: float = 1.0
    tau_low: float = COMPETENCE_BAR
    # Which brains the gate asks first, and which single brain is taken as
    # authoritative for an intent, by the names the brains are registered
    # under with the router. The defaults are the demo brains' names; a
    # deployment that names its brains otherwise sets these, or the gate
    # finds nothing it recognises and asks only the first brain it has.
    cheap_tier: tuple = DEFAULT_CHEAP_TIER
    authoritative: dict = field(default_factory=lambda: dict(DEFAULT_AUTHORITATIVE))
    # Keyword-only, so that a GateConfig built positionally before this field
    # existed keeps its meaning.
    use_match_strength: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        # A bare string would be read as a collection of characters.
        if isinstance(self.cheap_tier, str) or not all(
                isinstance(b, str) for b in self.cheap_tier):
            raise TypeError("cheap_tier must be a sequence of brain names")
        self.cheap_tier = tuple(self.cheap_tier)
        if not isinstance(self.authoritative, dict) or not all(
                isinstance(k, str) and isinstance(v, str)
                for k, v in self.authoritative.items()):
            raise TypeError("authoritative must map an intent to a brain name")
        # Copies: `dataclasses.replace` (how a tenant's gate is derived from
        # the router's) and a caller's own dict would otherwise share them.
        self.authoritative = dict(self.authoritative)
        self.weights = dict(self.weights)

    def active(self, now: float | None = None) -> bool:
        if not self.enabled:
            return False
        if self.suspend_until is not None:
            now = time.time() if now is None else now
            if now < self.suspend_until:
                return False
        return True

    @classmethod
    def from_dict(cls, d: dict) -> "GateConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
