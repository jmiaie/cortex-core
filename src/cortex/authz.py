"""Authorization hook for expensive recall modes.

The cost-benefit gate exists to bound spend; per-call overrides like
`gate="force_fanout"` and `accuracy_hint="high"` bypass it, so in multi-tenant
deployments they're a DoS/cost vector unless authorized. Inject an Authorizer
to gate them; the default is permissive (back-compat for single-tenant use).
"""
from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable


@runtime_checkable
class Authorizer(Protocol):
    def __call__(self, principal: Optional[str], mode: str) -> bool: ...


class UnauthorizedMode(PermissionError):
    """Raised when an authorizer denies an expensive-mode override."""


def allow_all(principal: Optional[str], mode: str) -> bool:
    return True


def deny_force_modes(principal: Optional[str], mode: str) -> bool:
    """Default-secure preset: only the `auto` plan is unconditionally allowed."""
    return mode == "auto"


def principal_allowlist(allowed: set[str]) -> Authorizer:
    """Return an authorizer that allows force modes only for principals in `allowed`."""

    def check(principal: Optional[str], mode: str) -> bool:
        if mode == "auto":
            return True
        return principal is not None and principal in allowed

    return check
