"""Per-tenant trust policy and gate configuration.

A `Router` has one trust policy and one gate. In a deployment that serves
several tenants (`recall(..., principal=...)`), each tenant can have its own:

    router = Router(brains, tenants={
        "acme": TenantConfig(trust_policy=acme_policy),
        "globex": TenantConfig(gate=GateConfig(tau_low=0.4)),
    })

A tenant inherits whatever it does not set. A principal with no entry, and a
call with no principal, use the router's own policy and gate.

`tenants` can also be a callable `principal -> TenantConfig | None`, for
configuration that lives elsewhere. It is called on every recall, so it
should be cheap; if it raises, the recall fails with `TenantConfigError`
rather than falling back to the router's defaults, because the defaults may
be more permissive than the tenant's own policy.

What this is not: data isolation. Every tenant searches the same brains. And
the principal is whatever the caller passed: over HTTP, turn on token auth
(`cortex.auth`) so a caller cannot claim to be another tenant.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Optional

from .router.config import GateConfig
from .trust import TrustPolicy


@dataclass(frozen=True)
class TenantConfig:
    # Classifies origins into trust tiers for this tenant. None: the router's.
    trust_policy: TrustPolicy | None = None
    # A `GateConfig` (thresholds, on/off, fallback) applied to the rule gate,
    # or a complete gate object (`plan`, `should_escalate`, `competence`), for
    # example a `LearnedGate`. None: the router's.
    gate: Any = None

    def __post_init__(self) -> None:
        if self.trust_policy is not None and not isinstance(self.trust_policy, TrustPolicy):
            raise TypeError("TenantConfig.trust_policy must be a TrustPolicy or None")
        if self.gate is not None and not isinstance(self.gate, GateConfig) and not all(
                hasattr(self.gate, name) for name in ("plan", "should_escalate", "competence")):
            raise TypeError(
                "TenantConfig.gate must be a GateConfig, a gate object "
                "(plan / should_escalate / competence), or None")


TenantResolver = Callable[[Optional[str]], Optional[TenantConfig]]
Tenants = Mapping[str, TenantConfig] | TenantResolver


class TenantConfigError(RuntimeError):
    """A tenant's configuration could not be resolved. The recall is refused."""
