from cortex import InMemoryTelemetry, Router, TTLCache
from cortex.adapters.base import Brain, Result
from cortex.adapters.locus import LocusBrain
from cortex.trust import Trust


class CountingBrain(Brain):
    name = "counter"
    trust = Trust.INTERNAL
    competence = {"factual": 0.9}

    def __init__(self):
        super().__init__()
        self.calls = 0

    def search(self, query, limit=5):
        self.calls += 1
        return [Result(id="x", text=query, score=1.0, origin="docs/x")]


def test_cache_is_scoped_per_principal():
    cb = CountingBrain()
    cache = TTLCache(ttl_s=60)
    r = Router({"counter": cb}, cache=cache)
    r.recall("alice", principal="tenant_a")
    r.recall("alice", principal="tenant_b")  # different principal, must MISS
    assert cb.calls == 2
    # Same principal: HIT.
    r.recall("alice", principal="tenant_a")
    assert cb.calls == 2
    r.close()


def test_anonymous_principal_has_its_own_cache_namespace():
    cb = CountingBrain()
    cache = TTLCache(ttl_s=60)
    r = Router({"counter": cb}, cache=cache)
    r.recall("alice")                         # principal=None
    r.recall("alice", principal="tenant_a")   # principal=A → miss
    assert cb.calls == 2
    r.recall("alice")                         # principal=None → hit
    assert cb.calls == 2
    r.close()


def test_telemetry_event_carries_principal():
    tel = InMemoryTelemetry()
    r = Router({"locus": LocusBrain()}, telemetry=tel)
    r.recall("Alice", principal="tenant_a")
    r.recall("Alice")  # no principal
    r.close()
    assert tel.events[0]["principal"] == "tenant_a"
    assert tel.events[1]["principal"] is None


def test_response_carries_principal():
    r = Router({"locus": LocusBrain()})
    resp = r.recall("Alice", principal="tenant_a")
    assert resp.principal == "tenant_a"
    resp2 = r.recall("Alice")
    assert resp2.principal is None
    r.close()
