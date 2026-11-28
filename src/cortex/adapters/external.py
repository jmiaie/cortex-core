"""Base for a brain that reaches an external third-party service over HTTP.

Compat boundary: we call its public interface, we do not vendor its code.
Endpoints must be allowlisted on construction; an unset endpoint disables the
brain. Default trust ceiling is EXTERNAL.

This class is a stub: its `search` is not wired to anything. To consult an
MCP server (GBrain's `gbrain serve`, another cortex) use
`cortex.adapters.McpBrain`, which is. Subclass this one for a service that
speaks something else and implement `search`.
"""
from __future__ import annotations

from urllib.parse import urlparse

from ..trust import Trust
from .base import Brain, Result


def endpoint_allowed(endpoint: str, allowlist: list[str] | tuple[str, ...]) -> bool:
    """Whether `endpoint` is an http(s) URL equal to, or under, an entry of
    `allowlist`. An empty allowlist allows nothing: a brain with no list
    cannot make egress."""
    if not allowlist:
        return False
    if urlparse(endpoint).scheme not in ("http", "https"):
        return False
    for prefix in allowlist:
        if endpoint == prefix or endpoint.startswith(prefix.rstrip("/") + "/"):
            return True
    return False


class ExternalBrain(Brain):
    name = "external"
    trust = Trust.EXTERNAL
    competence = {"factual": 0.6, "conceptual": 0.6, "relational": 0.6,
                  "synthesis": 0.7, "ambiguous": 0.5}

    def __init__(self, endpoint: str | None = None,
                 endpoint_allowlist: list[str] | None = None):
        super().__init__()
        self.endpoint_allowlist = list(endpoint_allowlist or [])
        if endpoint is not None and not self._allowed(endpoint):
            raise ValueError(
                f"endpoint not allowlisted: {endpoint!r} "
                f"(allowlist={self.endpoint_allowlist or 'empty'})"
            )
        self.endpoint = endpoint

    def _allowed(self, endpoint: str) -> bool:
        # Secure-by-default: a brain with no allowlist cannot make egress.
        return endpoint_allowed(endpoint, self.endpoint_allowlist)

    def search(self, query: str, limit: int = 5) -> list[Result]:
        if not self.endpoint:
            return []
        raise NotImplementedError("wire ExternalBrain.search to the remote endpoint")

    def status(self) -> dict:
        return {"name": self.name, "ok": self.endpoint is not None,
                "trust": self.trust.value}
