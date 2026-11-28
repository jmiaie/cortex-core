"""Origin mapping for the real-engine adapters, exercised with fake engines
so it runs without Locus/OMPA installed.

Origins are the join key for RRF, consensus and trust rules: two brains over
the same vault must report the same string for the same file.
"""
from dataclasses import dataclass, field

from cortex.adapters import locus_engine, ompa_engine
from cortex.adapters.base import Result, normalize_origin
from cortex.adapters.locus_engine import LocusEngineBrain
from cortex.adapters.ompa_engine import OmpaEngineBrain
from cortex.fusion.rrf import rrf
from cortex.router.router import Router
from cortex.trust import DEFAULT_POLICY, Trust


def test_normalize_relative_passthrough():
    assert normalize_origin("people/alice.md") == "people/alice.md"
    assert normalize_origin("./people/alice.md") == "people/alice.md"
    assert normalize_origin("people\\alice.md") == "people/alice.md"
    assert normalize_origin("") == ""


def test_normalize_absolute_under_root(tmp_path):
    f = tmp_path / "people" / "alice.md"
    assert normalize_origin(str(f), tmp_path) == "people/alice.md"
    assert normalize_origin(str(f), str(tmp_path) + "/") == "people/alice.md"


def test_normalize_outside_root_stays_absolute(tmp_path):
    # A sibling whose name merely shares the root's prefix is not inside it.
    outside = str(tmp_path) + "-evil/people/alice.md"
    out = normalize_origin(outside, tmp_path)
    assert out == outside
    assert DEFAULT_POLICY.classify(out) is Trust.UNTRUSTED


def test_normalize_collapses_dot_segments():
    # `notes/../people/x` must not be classified by its leading segment.
    assert normalize_origin("notes/../people/x.md") == "people/x.md"
    assert normalize_origin("../people/x.md") == "../people/x.md"


@dataclass
class _Chunk:
    chunk_id: str
    doc_path: str
    score: float
    content: str = "text"
    provenance: str = "bm25"
    entities: list = field(default_factory=list)


class _FakeLocus:
    def __init__(self, store_path):
        self.calls = []

    def retrieve(self, query, limit=5, **kw):
        self.calls.append(kw)
        return [
            _Chunk("c1", "people/alice.md", 3.0, provenance="bm25"),
            _Chunk("c2", "people/alice.md", 2.0, provenance="link:hop1"),
            _Chunk("c3", "kg/alice.md", 1.0, provenance="kg"),
        ]


@dataclass
class _Hit:
    path: str
    score: float
    content_excerpt: str = "text"
    match_type: str = "keyword"


def _fake_ompa(vault):
    class _FakeOmpa:
        def __init__(self, vault_path):
            pass

        def search(self, query, limit=5, **kw):
            return [_Hit(f"{vault}/people/alice.md", 2.0),
                    _Hit(f"{vault}/notes/n1.md", 1.0)]
    return _FakeOmpa


def test_locus_origin_is_doc_path_not_signal(monkeypatch):
    monkeypatch.setattr(locus_engine, "_require_locus", lambda: _FakeLocus)
    b = LocusEngineBrain(store_path="unused")
    out = b.search("alice")
    assert [r.origin for r in out] == ["people/alice.md", "people/alice.md", "kg/alice.md"]
    assert [r.metadata["signal"] for r in out] == ["bm25", "link:hop1", "kg"]
    assert [r.id for r in out] == ["c1", "c2", "c3"]
    assert "mode" not in b._engine.calls[0]


def test_locus_mode_passthrough(monkeypatch):
    monkeypatch.setattr(locus_engine, "_require_locus", lambda: _FakeLocus)
    b = LocusEngineBrain(store_path="unused", mode="hybrid")
    b.search("alice")
    assert b._engine.calls[0]["mode"] == "hybrid"


def test_ompa_origin_is_vault_relative(monkeypatch, tmp_path):
    monkeypatch.setattr(ompa_engine, "_require_ompa", lambda: _fake_ompa(tmp_path))
    b = OmpaEngineBrain(vault_path=str(tmp_path))
    out = b.search("alice")
    assert [r.origin for r in out] == ["people/alice.md", "notes/n1.md"]
    assert out[0].metadata["path"] == f"{tmp_path}/people/alice.md"


def test_two_engines_corroborate_the_same_file(monkeypatch, tmp_path):
    monkeypatch.setattr(locus_engine, "_require_locus", lambda: _FakeLocus)
    monkeypatch.setattr(ompa_engine, "_require_ompa", lambda: _fake_ompa(tmp_path))
    router = Router({
        "locus": LocusEngineBrain(store_path="unused", name="locus"),
        "ompa": OmpaEngineBrain(vault_path=str(tmp_path), name="ompa"),
    })
    try:
        resp = router.recall("alice", gate="force_fanout")
    finally:
        router.close()
    assert resp.corroboration["people/alice.md"] == ["locus", "ompa"]
    origins = [r.origin for r in resp.results]
    assert len(origins) == len(set(origins))
    assert not any(b["rejected"] for b in resp.brain_outcomes)


def test_rrf_counts_each_origin_once_per_list():
    def r(origin, score, brain):
        return Result(id=origin + str(score), text="", score=score, origin=origin, brain=brain)
    # Brain a returns three chunks of doc X; brains b and c agree on doc Y.
    a = [r("x", 3.0, "a"), r("x", 2.0, "a"), r("x", 1.0, "a")]
    b = [r("y", 1.0, "b")]
    c = [r("y", 1.0, "c")]
    fused = rrf([a, b, c])
    assert [f.origin for f in fused] == ["y", "x"]
    # Later distinct origins are not pushed down by the duplicates above them.
    fused = rrf([[r("x", 3.0, "a"), r("x", 2.0, "a"), r("z", 1.0, "a")]], k=60)
    assert fused[1].metadata["rrf_score"] == 1.0 / 61


def test_normalize_ignores_filesystem_root_and_empty_root():
    assert normalize_origin("/people/a.md", "/") == "/people/a.md"
    assert normalize_origin("/people/a.md", "") == "/people/a.md"
    assert DEFAULT_POLICY.classify(normalize_origin("/people/a.md", "/")) is Trust.UNTRUSTED


def test_normalize_windows_drive_paths():
    assert normalize_origin("C:\\vault\\people\\a.md", "C:\\vault") == "people/a.md"
    assert normalize_origin("C:/people/a.md", "C:/") == "C:/people/a.md"
    assert normalize_origin("C:/other/people/a.md", "C:/vault") == "C:/other/people/a.md"


def test_origin_prefix_namespaces_third_party_content(monkeypatch, tmp_path):
    # A brain over downloaded content must not land in the INTERNAL tier just
    # because its tree has a folder called docs/ or notes/.
    monkeypatch.setattr(locus_engine, "_require_locus", lambda: _FakeLocus)
    monkeypatch.setattr(ompa_engine, "_require_ompa", lambda: _fake_ompa(tmp_path))
    router = Router({
        "locus": LocusEngineBrain(store_path="unused", name="locus",
                                  trust=Trust.EXTERNAL, origin_prefix="web/"),
        "ompa": OmpaEngineBrain(vault_path=str(tmp_path), name="ompa",
                                trust=Trust.EXTERNAL, origin_prefix="web"),
    })
    try:
        resp = router.recall("alice", gate="force_fanout")
    finally:
        router.close()
    assert resp.results
    assert all(r.origin.startswith("web/") for r in resp.results)
    assert all(r.metadata["trust"] == "external" for r in resp.results)
    assert resp.corroboration["web/people/alice.md"] == ["locus", "ompa"]
    assert not any(b["rejected"] for b in resp.brain_outcomes)


def test_lower_ceiling_brain_without_prefix_is_rejected(monkeypatch, tmp_path):
    # Documented consequence of path origins: an EXTERNAL brain emitting bare
    # `people/...` claims an INTERNAL origin, so the trust ceiling drops it.
    monkeypatch.setattr(ompa_engine, "_require_ompa", lambda: _fake_ompa(tmp_path))
    router = Router({"ompa": OmpaEngineBrain(vault_path=str(tmp_path), name="ompa",
                                             trust=Trust.EXTERNAL)})
    try:
        resp = router.recall("alice", gate="force_fanout")
    finally:
        router.close()
    assert resp.results == []
    assert resp.brain_outcomes[0]["rejected"] == 2
