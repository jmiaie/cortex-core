import time

from cortex import Router, TTLCache
from cortex.adapters.base import Brain, Result
from cortex.adapters.locus import LocusBrain
from cortex.cache import normalize_query


def test_ttl_cache_get_set_expire():
    c = TTLCache(ttl_s=0.05, max_size=10)
    c.set("k", "v")
    assert c.get("k") == "v"
    time.sleep(0.1)
    assert c.get("k") is None  # expired


def test_ttl_cache_size_eviction():
    c = TTLCache(ttl_s=60, max_size=2)
    c.set("a", 1); c.set("b", 2); c.set("c", 3)
    # one of a/b/c was evicted
    present = sum(c.get(k) is not None for k in "abc")
    assert present == 2


def test_normalize_query_collapses_and_casefolds():
    assert normalize_query("  Alice   Acme ") == normalize_query("alice acme")


class CountingBrain(Brain):
    name = "counter"
    competence = {"factual": 0.9}
    from cortex.trust import Trust as _T
    trust = _T.INTERNAL

    def __init__(self):
        super().__init__()
        self.calls = 0

    def search(self, query, limit=5):
        self.calls += 1
        return [Result(id="x", text=query, score=1.0, origin="docs/x")]


def test_router_uses_cache_to_skip_repeat_brain_calls():
    cb = CountingBrain()
    cache = TTLCache(ttl_s=60)
    r = Router({"counter": cb}, cache=cache)
    r.recall("alice")
    r.recall("alice")  # second call should hit cache
    assert cb.calls == 1
    # Cache normalization collapses casing/whitespace.
    r.recall("  ALICE  ")
    assert cb.calls == 1
    assert cache.stats()["hits"] >= 2
    r.close()


def test_cached_call_is_marked_in_outcomes():
    r = Router({"locus": LocusBrain()}, cache=TTLCache(ttl_s=60))
    r.recall("Alice")
    resp = r.recall("Alice")
    locus_out = [o for o in resp.brain_outcomes if o["brain"] == "locus"][0]
    assert locus_out["cached"] is True
    assert locus_out["status"] == "cached"
    r.close()
