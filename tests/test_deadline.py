import time

from cortex import Router
from cortex.adapters.base import Brain, Result
from cortex.adapters.locus import LocusBrain
from cortex.trust import Trust


class SlowBrain(Brain):
    name = "slow"
    trust = Trust.INTERNAL
    competence = {"factual": 0.9}

    def search(self, query, limit=5):
        time.sleep(0.2)
        return [Result(id="s", text="slow", score=1.0, origin="docs/s")]


def test_deadline_caps_total_latency():
    r = Router({"locus": LocusBrain(), "slow": SlowBrain()}, timeout_s=5.0)
    t0 = time.perf_counter()
    resp = r.recall("Alice", gate="force_fanout", deadline_ms=50)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 200  # well under the slow brain's 200ms sleep
    statuses = {o["brain"]: o["status"] for o in resp.brain_outcomes}
    assert statuses["slow"] == "timeout"
    r.close()


def test_deadline_exhausted_skips_escalation():
    # Subset plan returns fast; deadline already exhausted -> no escalation pass.
    r = Router({"locus": LocusBrain(), "slow": SlowBrain()},
               timeout_s=5.0)
    t0 = time.perf_counter()
    # `auto` plans the cheap subset (locus,kg). With no `kg`, just locus.
    # accuracy_hint=high would normally trigger escalation, but with a tiny
    # deadline the escalation pass must be skipped.
    resp = r.recall("Alice", accuracy_hint=None, deadline_ms=1)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 100
    # 'slow' was not part of the auto-plan subset, so it shouldn't appear at all.
    assert "slow" not in [o["brain"] for o in resp.brain_outcomes]
    r.close()


def test_deadline_none_preserves_default_behavior():
    r = Router({"locus": LocusBrain()})
    resp = r.recall("Alice")
    assert resp.results
    r.close()
