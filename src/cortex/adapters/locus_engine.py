"""Real Locus engine adapter — optional dependency.

Wraps `locus.LocusEngine` (six-signal vectorless retrieval over a Locus
store). Locus is *not* a hard dependency of cortex; this module imports it
lazily at construction time so cortex stays installable without it.

Install Locus alongside cortex when you want this adapter:
    pip install locus-rag   # the PyPI project named `locus` is unrelated
or path-install from a local clone:
    pip install -e /path/to/locus
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..trust import Trust
from .base import Brain, Result, normalize_origin


if TYPE_CHECKING:  # for type-checkers only
    from locus import LocusEngine  # noqa: F401


def _require_locus() -> Any:
    try:
        from locus import LocusEngine
    except ImportError as e:  # pragma: no cover - exercised when locus is absent
        raise ImportError(
            "LocusEngineBrain requires the `locus` package (distribution "
            "`locus-rag`). Install with `pip install locus-rag` or "
            "path-install from a local clone."
        ) from e
    return LocusEngine


class LocusEngineBrain(Brain):
    """Production-grade Locus retrieval behind the cortex Brain interface.

    Maps `locus.ScoredChunk` -> `cortex.Result`. The origin is the chunk's
    `doc_path`, normalized to a corpus-relative POSIX path so trust rules
    (`people/*`, `kg/*`) match and other brains over the same vault
    corroborate the same origin. Locus's `provenance` is the retrieval signal
    that surfaced the chunk (`bm25`, `kg`, `link:hop1`, ...), not where the
    content came from; it is kept on `Result.metadata["signal"]`.

    Trust follows the origin: with the default policy, files under `people/`,
    `notes/`, `docs/` or `kg/` resolve to INTERNAL and are not
    injection-neutralized. That is right for your own vault. For a store
    built from third-party content, set `origin_prefix` (e.g. `"web/"`) and
    `trust=Trust.EXTERNAL` so results resolve to that tier instead.

    `origin_root`: the directory that was indexed, needed only if the store
    holds absolute doc paths. `mode`: Locus retrieval mode (`"bm25"` /
    `"hybrid"`); None uses the engine default.
    """

    name = "locus_engine"
    trust = Trust.INTERNAL
    lineage = "vault"
    # Matches words (BM25, term counts), so how many of the query's words a hit
    # contains says how strong the match is; see `cortex.fusion.strength`.
    match_strength = "lexical"
    competence = {
        "factual": 0.9, "conceptual": 0.85, "relational": 0.75,
        "synthesis": 0.6, "ambiguous": 0.7,
    }

    def __init__(self, store_path: str = ".locus", *,
                 name: str | None = None, trust: Trust | None = None,
                 lineage: str | None = None,
                 use_links: bool = True, use_cache: bool = True,
                 origin_root: str | None = None, mode: str | None = None,
                 origin_prefix: str = ""):
        LocusEngine = _require_locus()
        if name:
            self.name = name
        if trust is not None:
            self.trust = trust
        if lineage is not None:
            self.lineage = lineage
        super().__init__()
        self._engine = LocusEngine(store_path=store_path)
        self.use_links = use_links
        self.use_cache = use_cache
        self.origin_root = origin_root
        self.mode = mode
        self.origin_prefix = origin_prefix

    def search(self, query: str, limit: int = 5) -> list[Result]:
        kwargs: dict[str, Any] = {}
        if self.mode is not None:
            kwargs["mode"] = self.mode
        chunks = self._engine.retrieve(
            query, limit=limit,
            use_links=self.use_links, use_cache=self.use_cache, **kwargs,
        )
        out: list[Result] = []
        for c in chunks:
            origin = normalize_origin(getattr(c, "doc_path", ""), self.origin_root,
                                      self.origin_prefix)
            out.append(Result(
                id=getattr(c, "chunk_id", origin),
                text=getattr(c, "content", ""),
                score=float(getattr(c, "score", 0.0)),
                origin=origin,
                metadata={
                    "doc_path": getattr(c, "doc_path", ""),
                    "signal": getattr(c, "provenance", ""),
                    "entities": list(getattr(c, "entities", []) or []),
                },
            ))
        return out

    def status(self) -> dict:
        return {"name": self.name, "ok": True, "trust": self.trust.value,
                "backend": "locus.LocusEngine"}
