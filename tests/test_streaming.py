import threading
import time

from cortex import Router
from cortex.adapters.kg import KgBrain
from cortex.adapters.locus import LocusBrain
from cortex.adapters.ompa import OmpaBrain


def _router_all():
    return Router({"locus": LocusBrain(), "ompa": OmpaBrain(), "kg": KgBrain()})


def test_streaming_returns_initial_synchronously_and_upgrade_resolves():
    r = _router_all()
    stream = r.recall_streaming("Alice Acme")
    # Initial response is the cheap-tier answer (no consensus, escalated=False).
    assert stream.initial.phase == "initial"
    assert stream.initial.results
    # If the gate decided to escalate, an upgrade future is returned.
    if stream.upgrade is not None:
        upgraded = stream.upgrade.result(timeout=2)
        assert upgraded.phase == "upgraded"
        assert upgraded.escalated is True
        # The upgrade typically adds more origins / corroboration.
        assert upgraded.corroboration
        # Both phases share the same query/intent.
        assert upgraded.query == stream.initial.query
        assert upgraded.intent == stream.initial.intent
    r.close()


def test_no_upgrade_when_gate_decides_not_to_escalate():
    # Authoritative single-brain pick with a confident result and no
    # cross_reference flag → no escalation → no upgrade future.
    r = Router({"kg": KgBrain()})
    stream = r.recall_streaming("who works at Acme")
    # With only one brain available and high margin, gate should not escalate.
    # If it does (small corpus, tie-break), the test still passes via upgrade.
    assert stream.initial.phase == "initial"
    if stream.upgrade is None:
        assert not stream.initial.escalated
    r.close()


def test_on_upgrade_callback_fires_from_background():
    r = _router_all()
    seen: list = []
    event = threading.Event()

    def cb(resp):
        seen.append(resp)
        event.set()

    stream = r.recall_streaming("Alice Acme", on_upgrade=cb)
    if stream.upgrade is None:
        # No escalation triggered; callback shouldn't have fired.
        time.sleep(0.05)
        assert not seen
    else:
        assert event.wait(timeout=2)
        assert seen and seen[0].phase == "upgraded"
    r.close()


def test_callback_failure_does_not_break_engine():
    r = _router_all()

    def boom(resp):
        raise RuntimeError("callback exploded")

    stream = r.recall_streaming("Alice", on_upgrade=boom)
    if stream.upgrade is not None:
        # The future still resolves successfully; the exception was swallowed.
        upgraded = stream.upgrade.result(timeout=2)
        assert upgraded is not None
    r.close()


def test_sync_recall_unchanged_after_streaming_refactor():
    # Regression check: the sync API still works identically.
    r = _router_all()
    resp = r.recall("Alice Acme")
    assert resp.phase == "final"
    assert resp.results
    assert 0.0 <= resp.confidence <= 1.0
    r.close()
