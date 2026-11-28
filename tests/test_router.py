from cortex.adapters.kg import KgBrain
from cortex.adapters.locus import LocusBrain
from cortex.adapters.ompa import OmpaBrain
from cortex.router.router import Router


def _router():
    return Router({"locus": LocusBrain(), "ompa": OmpaBrain(), "kg": KgBrain()})


def test_recall_returns_results_and_observability():
    resp = _router().recall("Alice Acme")
    assert resp.results
    assert resp.brains_called
    assert 0.0 <= resp.confidence <= 1.0
    assert resp.latency_ms >= 0
    assert resp.intent


def test_force_fanout_calls_all_and_cross_references():
    resp = _router().recall("Alice", gate="force_fanout")
    assert set(resp.brains_called) == {"locus", "ompa", "kg"}
    assert resp.corroboration


def test_gate_off_falls_back_to_fanout():
    resp = _router().recall("Alice", gate="off")
    assert set(resp.brains_called) == {"locus", "ompa", "kg"}


def test_relational_query_routes_to_kg_first():
    resp = _router().recall("who works at Acme")
    assert resp.plan.mode == "single" and resp.plan.brains == ["kg"]


def test_corroboration_collapses_shared_origin():
    resp = _router().recall("Alice", gate="force_fanout")
    assert resp.corroboration.get("people/alice") == ["locus", "ompa"]
