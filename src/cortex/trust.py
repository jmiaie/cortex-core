"""Per-origin trust tiers and rules.

Trust is a property of the *origin* (where content came from), not the brain.
A brain may surface content from multiple tiers (e.g. a vault brain holds both
user notes and ingested emails). The router uses these tiers to:
  (a) annotate results with explicit trust metadata for downstream agents/UI,
  (b) drive sanitization aggressiveness via sanitize.render(),
  (c) enforce provenance integrity: a brain with a given trust ceiling cannot
      surface results from a stricter (more trusted) tier.
"""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from enum import Enum


class Trust(str, Enum):
    SYSTEM = "system"        # config / infra-injected; safest
    INTERNAL = "internal"    # first-party content (own notes)
    SHARED = "shared"        # multi-author shared spaces
    EXTERNAL = "external"    # ingested third-party content (email, web)
    UNTRUSTED = "untrusted"  # default; unknown / anonymous

    @property
    def rank(self) -> int:
        # Lower rank = more trusted. Used for ordering, not just equality.
        return _RANK[self.value]


_RANK = {"system": 0, "internal": 1, "shared": 2, "external": 3, "untrusted": 4}


@dataclass(frozen=True)
class TrustRule:
    pattern: str  # fnmatch-style; matched case-sensitively against origin
    tier: Trust


@dataclass
class TrustPolicy:
    rules: list[TrustRule] = field(default_factory=list)
    default: Trust = Trust.UNTRUSTED

    def classify(self, origin: str) -> Trust:
        for r in self.rules:
            if fnmatch.fnmatchcase(origin, r.pattern):
                return r.tier
        return self.default

    @classmethod
    def from_dict(cls, d: dict) -> "TrustPolicy":
        rules = [TrustRule(pattern=r["pattern"], tier=Trust(r["tier"]))
                 for r in d.get("rules", [])]
        return cls(rules=rules, default=Trust(d.get("default", "untrusted")))


DEFAULT_POLICY = TrustPolicy(
    rules=[
        TrustRule("kg/*", Trust.INTERNAL),
        TrustRule("people/*", Trust.INTERNAL),
        TrustRule("notes/*", Trust.INTERNAL),
        TrustRule("docs/*", Trust.INTERNAL),
        TrustRule("shared/*", Trust.SHARED),
        TrustRule("email/*", Trust.EXTERNAL),
        TrustRule("web/*", Trust.EXTERNAL),
    ],
    default=Trust.UNTRUSTED,
)
