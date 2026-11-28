"""Brain backend interface: every retrieval source the router can call."""
from __future__ import annotations

import copy
import os
import posixpath
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..trust import Trust


@dataclass
class Result:
    id: str
    text: str
    # Higher is better, and zero or below means no match. Only the shape of a
    # brain's own scores is used (each is rescaled to the brain's best hit),
    # so the scale is the brain's business. But a brain that reports
    # distances (lower is better), or zero or negative scores, must convert
    # them: such hits carry no support and rank last after escalation. A
    # brain that scores every hit the same gets its full competence on each.
    score: float
    origin: str
    brain: str = ""
    metadata: dict = field(default_factory=dict)
    # How strong the match is in absolute terms, in [0, 1], where 1 is as good
    # as a hit can be (every term of the query found; whatever the engine can
    # say). `score` is only read relative to the brain's own best hit, so it
    # cannot tell a strong sole match from a weak one; this can. None means
    # the brain does not say, and counts for nothing either way. A brain that
    # sets it itself is trusted over `Brain.match_strength`; see
    # `cortex.fusion.strength`. A value `float()` accepts is clamped to [0, 1];
    # anything else counts as 0 (no strength), never as unknown.
    strength: float | None = None


def derive(r: Result, **changes: object) -> Result:
    """A copy of `r` with some fields changed, and every other attribute as it
    was. The router copies every result it is handed (to stamp the brain, to
    annotate trust, to keep the cache clean of stamping). `dataclasses.replace`
    would call the result's class with *every* field by keyword, so a `Result`
    subclass written before a field was added (with its own `__init__` that
    does not take it) would fail on the first copy and cost its brain every
    result. This does not call `__init__`."""
    clone = copy.copy(r)
    for name, value in changes.items():
        object.__setattr__(clone, name, value)
    return clone


def normalize_origin(path: str, root: str | os.PathLike | None = None,
                     prefix: str = "") -> str:
    """Canonical origin for a file-backed result: a POSIX path relative to
    the corpus root (`people/alice.md`).

    Engines disagree on how they name the same file (Locus: root-relative,
    OMPA: absolute). Origins are the join key for RRF, consensus corroboration
    and trust rules, so every file-backed adapter must emit the same string
    for the same document. A path outside `root` is returned as-is (absolute),
    which matches no relative trust rule and so stays at the policy default.

    `prefix` namespaces the result (`web/` + `docs/x.md`). Trust is decided
    from the origin string alone, so a brain over third-party content must
    not emit bare `docs/...` or `notes/...`: give it a prefix that the trust
    policy maps to the right tier.

    Limits: a relative `path` is taken as already relative to the corpus root
    (it cannot be checked against `root`), and an empty or filesystem-root
    `root` is ignored rather than stripping every path to a relative one.
    """
    if not path:
        return ""
    p = str(path).replace("\\", "/")
    if root is not None and str(root) and _is_abs(p):
        for base in (os.path.abspath(root), os.path.realpath(root), str(root)):
            base = base.replace("\\", "/").rstrip("/")
            # base is "" for "/" and "C:" for a drive root: never relativize
            # against the whole filesystem.
            if not base or _DRIVE_ONLY.fullmatch(base):
                continue
            if p.startswith(base + "/"):
                p = p[len(base) + 1:]
                break
    p = posixpath.normpath(p)
    if p == ".":
        return ""
    if prefix:
        p = prefix.rstrip("/") + "/" + p.lstrip("/")
    return p


_DRIVE_ONLY = re.compile(r"[A-Za-z]:")


def _is_abs(p: str) -> bool:
    return posixpath.isabs(p) or re.match(r"[A-Za-z]:/", p) is not None


class Brain(ABC):
    name: str = "brain"
    competence: dict[str, float] = {}  # class-level declarative default
    # Maximum trust tier this brain may surface. A locus/ompa over your own
    # vault is INTERNAL; a web-ingest brain is EXTERNAL. The router rejects
    # results whose origin resolves to a stricter (more trusted) tier than
    # the brain's ceiling — that's how a compromised/external brain is kept
    # from forging internal-tier corroboration.
    trust: Trust = Trust.UNTRUSTED
    # Optional lineage class. Brains sharing a lineage (e.g. two views of the
    # same upstream vault) have their competence collapsed in consensus so
    # correlated weak brains cannot outvote one authority. Empty = independent.
    lineage: str = ""
    # How the router should measure the strength of this brain's hits, when
    # the brain does not set `Result.strength` itself: "lexical" (the share of
    # the query's terms found in the hit's text, right for engines that match
    # words) or "" (not measured: engines that match meaning, or whose scores
    # already say how strong a match is). Measured strength can only lower a
    # hit's support, so it makes the gate escalate more, never less; a
    # deployment can switch it off per brain (`match_strength = "none"`) or
    # for the gate (`GateConfig.use_match_strength`).
    match_strength: str = ""

    def __init__(self) -> None:
        # Per-instance copy so a caller mutating one brain's competence cannot
        # poison every instance through the shared class attribute.
        self.competence = dict(type(self).competence)

    @abstractmethod
    def search(self, query: str, limit: int = 5) -> list[Result]:
        # Implementations should return freshly constructed Result objects. The
        # router defensively copies before tagging, but returning shared/cached
        # instances is still discouraged.
        ...

    def status(self) -> dict:
        return {"name": self.name, "ok": True, "trust": self.trust.value}
