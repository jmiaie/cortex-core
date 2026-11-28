"""Real OMPA memory layer adapter — optional dependency.

Wraps `ompa.Ompa.search` (vault / palace / temporal-KG hybrid search) behind
the cortex Brain interface. OMPA is *not* a hard dependency of cortex; this
module imports it lazily at construction time so cortex stays installable
without it.

Install OMPA alongside cortex when you want this adapter:
    pip install ompa
or path-install from a local clone:
    pip install -e /path/to/ompa
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..trust import Trust
from .base import Brain, Result, normalize_origin


if TYPE_CHECKING:  # for type-checkers only
    from ompa import Ompa  # noqa: F401


def _require_ompa() -> Any:
    try:
        from ompa import Ompa
    except ImportError as e:  # pragma: no cover - exercised when ompa is absent
        raise ImportError(
            "OmpaEngineBrain requires the `ompa` package. Install with "
            "`pip install ompa` or path-install from a local clone."
        ) from e
    return Ompa


class OmpaEngineBrain(Brain):
    """Production-grade OMPA vault search behind the cortex Brain interface.

    Maps `ompa.SearchResult` -> `cortex.Result`. OMPA returns absolute file
    paths; the origin is that path made relative to `vault_path`, so trust
    rules (`people/*`, `notes/*`) match and other brains over the same vault
    corroborate the same origin. Trust follows the origin: with the default
    policy, files under `people/`, `notes/`, `docs/` or `kg/` resolve to
    INTERNAL and are not injection-neutralized. For a vault of third-party
    content, set `origin_prefix` (e.g. `"web/"`) and `trust=Trust.EXTERNAL`.
    The absolute path and the match type
    (semantic/keyword/hybrid) are preserved on `Result.metadata`.
    """

    name = "ompa_engine"
    trust = Trust.INTERNAL
    lineage = "vault"
    # Matches words (BM25, term counts), so how many of the query's words a hit
    # contains says how strong the match is; see `cortex.fusion.strength`.
    match_strength = "lexical"
    competence = {
        "factual": 0.6, "conceptual": 0.85, "relational": 0.55,
        "synthesis": 0.95, "ambiguous": 0.75,
    }

    def __init__(self, vault_path: str, *,
                 name: str | None = None, trust: Trust | None = None,
                 lineage: str | None = None,
                 hybrid: bool = True,
                 wing: str | None = None, room: str | None = None,
                 vaults: list[str] | None = None,
                 origin_prefix: str = ""):
        Ompa = _require_ompa()
        if name:
            self.name = name
        if trust is not None:
            self.trust = trust
        if lineage is not None:
            self.lineage = lineage
        super().__init__()
        self._engine = Ompa(vault_path=vault_path)
        self.vault_path = vault_path
        self.origin_prefix = origin_prefix
        self.hybrid = hybrid
        self.wing = wing
        self.room = room
        self.vaults = vaults

    def search(self, query: str, limit: int = 5) -> list[Result]:
        results = self._engine.search(
            query, limit=limit, hybrid=self.hybrid,
            wing=self.wing, room=self.room, vaults=self.vaults,
        )
        out: list[Result] = []
        for r in results:
            path = str(getattr(r, "path", ""))
            origin = normalize_origin(path, self.vault_path, self.origin_prefix)
            out.append(Result(
                id=origin,
                text=getattr(r, "content_excerpt", ""),
                score=float(getattr(r, "score", 0.0)),
                origin=origin,
                metadata={"match_type": getattr(r, "match_type", "unknown"),
                          "path": path},
            ))
        return out

    def status(self) -> dict:
        return {"name": self.name, "ok": True, "trust": self.trust.value,
                "backend": "ompa.Ompa"}
