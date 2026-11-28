import time

from cortex import InMemoryTelemetry, Router
from cortex.adapters.base import Brain, Result
from cortex.adapters.locus import LocusBrain


class BrokenBrain(Brain):
    name = "broken"
    competence = {"factual": 0.9}

    def search(self, query, limit=5):
        raise RuntimeError("backend exploded")


class SlowBrain(Brain):
    name = "slow"
    competence = {"factual": 0.9}

    def search(self, query, limit=5):
        time.sleep(0.5)
        return [Result(id="slow", text="late", score=1.0, origin="slow")]


def test_failing_brain_is_isolated():
    r = Router({"locus": LocusBrain(), "broken": BrokenBrain()})
    resp = r.recall("Alice Acme", gate="force_fanout")
    statuses = {o["brain"]: o["status"] for o in resp.brain_outcomes}
    assert statuses["broken"] == "error"
    assert any(x.brain == "locus" for x in resp.results)  # other brains still answer
    r.close()


def test_slow_brain_times_out_without_hanging():
    r = Router({"locus": LocusBrain(), "slow": SlowBrain()}, timeout_s=0.05)
    start = time.perf_counter()
    resp = r.recall("Alice Acme", gate="force_fanout")
    elapsed = time.perf_counter() - start
    assert elapsed < 0.4  # did not wait the full 0.5s sleep
    statuses = {o["brain"]: o["status"] for o in resp.brain_outcomes}
    assert statuses["slow"] == "timeout"
    r.close()


def test_telemetry_records_each_recall():
    tel = InMemoryTelemetry()
    r = Router({"locus": LocusBrain()}, telemetry=tel)
    r.recall("Alice Acme")
    assert len(tel.events) == 1
    ev = tel.events[0]
    assert ev["intent"] and "query_hash" in ev and "query" not in ev  # query not logged by default
    assert ev["brain_outcomes"]
    r.close()


def test_telemetry_opt_in_query_logging():
    tel = InMemoryTelemetry()
    r = Router({"locus": LocusBrain()}, telemetry=tel, log_queries=True)
    r.recall("secret query")
    assert tel.events[0]["query"] == "secret query"
    r.close()


def test_competence_is_instance_isolated():
    a, b = LocusBrain(), LocusBrain()
    a.competence["factual"] = 0.0
    assert b.competence["factual"] != 0.0  # mutation did not leak via class attr
