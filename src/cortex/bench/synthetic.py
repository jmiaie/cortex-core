"""Deterministic synthetic corpus + query generator.

The corpus seeds three views over the same underlying facts so we can exercise
real cross-brain corroboration and conflict patterns:
  - vault   : prose `people/*`, `notes/*`, `docs/*`
  - kg      : `kg/*` typed edges with entity/value metadata
  - docs    : `docs/*` company descriptions (overlapping vault subset)
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..adapters.base import Brain, Result
from ..trust import Trust


@dataclass
class CorpusItem:
    origin: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class BenchQuery:
    query: str
    expected_origins: set[str]
    intent: str


def make_corpus(seed: int = 0, n_people: int = 20, n_companies: int = 8) -> list[CorpusItem]:
    rng = random.Random(seed)
    people = [f"person{i:03d}" for i in range(n_people)]
    companies = [f"company{i:03d}" for i in range(n_companies)]
    roles = ["engineer", "designer", "analyst", "researcher", "founder"]

    items: list[CorpusItem] = []
    works_at: dict[str, str] = {}

    for p in people:
        c = rng.choice(companies)
        r = rng.choice(roles)
        works_at[p] = c
        items.append(CorpusItem(
            origin=f"people/{p}",
            text=f"{p} works at {c} as {r}.",
            metadata={"entity": p, "value": c, "rel": "works_at"},
        ))
        items.append(CorpusItem(
            origin=f"kg/{p}",
            text=f"{p} -- works_at -- {c}",
            metadata={"entity": p, "value": c, "rel": "works_at"},
        ))

    for c in companies:
        items.append(CorpusItem(
            origin=f"docs/{c}",
            text=f"{c} is a private company building infrastructure.",
            metadata={"entity": c, "value": "private", "rel": "is_a"},
        ))

    # Cross-references: notes that mention person+company
    for i, p in enumerate(people[:max(1, n_people // 2)]):
        c = works_at[p]
        items.append(CorpusItem(
            origin=f"notes/note{i:03d}",
            text=f"Met with {p} from {c} to discuss roadmap.",
            metadata={},
        ))

    return items


def make_queries(corpus: list[CorpusItem], seed: int = 0,
                 per_intent: int = 10) -> list[BenchQuery]:
    rng = random.Random(seed)
    people = [ci for ci in corpus if ci.origin.startswith("people/")]
    docs = [ci for ci in corpus if ci.origin.startswith("docs/")]
    by_company: dict[str, set[str]] = {}
    for ci in corpus:
        if ci.metadata.get("rel") == "works_at":
            by_company.setdefault(ci.metadata["value"], set()).add(ci.origin)

    queries: list[BenchQuery] = []

    for ci in rng.sample(people, min(per_intent, len(people))):
        p = ci.metadata["entity"]
        queries.append(BenchQuery(
            query=p,
            expected_origins={f"people/{p}", f"kg/{p}"},
            intent="factual",
        ))

    for c in rng.sample(list(by_company), min(per_intent, len(by_company))):
        queries.append(BenchQuery(
            query=f"who works at {c}",
            expected_origins=set(by_company[c]),
            intent="relational",
        ))

    for ci in rng.sample(docs, min(per_intent, len(docs))):
        c = ci.metadata["entity"]
        queries.append(BenchQuery(
            query=f"tell me about {c}",
            expected_origins={f"docs/{c}"},
            intent="conceptual",
        ))

    for ci in rng.sample(docs, min(per_intent, len(docs))):
        c = ci.metadata["entity"]
        related = {x.origin for x in corpus if c in x.text}
        queries.append(BenchQuery(
            query=f"brief me on {c}",
            expected_origins=related,
            intent="synthesis",
        ))

    return queries


class CorpusBrain(Brain):
    """A bench-only brain that searches a fixed corpus subset. Configurable
    name/trust/lineage/competence/origin-filter so a single class powers the
    vault/kg/docs roles."""

    def __init__(self, items: list[CorpusItem], *, name: str,
                 trust: Trust = Trust.INTERNAL, lineage: str = "",
                 competence: dict | None = None,
                 origin_prefix: str | None = None):
        # Subclass-style init: must set class-ish attrs before super().__init__
        # so the per-instance competence copy works.
        self.__class__ = type(name, (CorpusBrain,), {
            "name": name, "trust": trust, "lineage": lineage,
            "competence": dict(competence or {}),
        })
        super().__init__()
        if origin_prefix:
            items = [i for i in items if i.origin.startswith(origin_prefix)]
        self._items = items

    def search(self, query: str, limit: int = 5) -> list[Result]:
        terms = [t for t in query.lower().split() if len(t) > 1]
        if not terms:
            return []
        hits = []
        for ci in self._items:
            txt = ci.text.lower()
            score = sum(1 for t in terms if t in txt)
            if score:
                hits.append(Result(
                    id=ci.origin, text=ci.text, score=float(score),
                    origin=ci.origin, metadata=dict(ci.metadata),
                ))
        hits.sort(key=lambda r: r.score, reverse=True)
        return hits[:limit]
