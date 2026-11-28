import pytest

from cortex import InMemoryTelemetry, Router
from cortex.adapters.kg import KgBrain
from cortex.adapters.locus import LocusBrain
from cortex.adapters.ompa import OmpaBrain
from cortex.replay import render_summary, replay, summarize

pytestmark = pytest.mark.filterwarnings("ignore:these events are of schema version")


def _logged_events():
    tel = InMemoryTelemetry()
    r = Router({"locus": LocusBrain()}, telemetry=tel, log_queries=True)
    for q in ["Alice", "who works at Acme", "brief me on Acme"]:
        r.recall(q)
    r.close()
    return tel.events


def test_replay_skips_events_without_logged_query():
    # No log_queries → events lack 'query' field → replay produces no entries.
    tel = InMemoryTelemetry()
    r = Router({"locus": LocusBrain()}, telemetry=tel)
    r.recall("Alice")
    r.close()
    new = Router({"locus": LocusBrain()})
    out = replay(tel.events, new)
    new.close()
    assert out == []


def test_replay_runs_through_new_router_and_reports_deltas():
    events = _logged_events()
    # New router includes more brains than the original, so plans and
    # confidence are expected to differ.
    new = Router({"locus": LocusBrain(), "ompa": OmpaBrain(), "kg": KgBrain()})
    rs = replay(events, new)
    new.close()
    assert rs and len(rs) == len(events)
    for r in rs:
        assert "intent" in r.replayed and "latency_ms" in r.replayed
        # Confidence is bounded.
        assert -1.0 <= r.confidence_delta <= 1.0


def test_summarize_aggregates_replay_results():
    events = _logged_events()
    new = Router({"locus": LocusBrain(), "ompa": OmpaBrain(), "kg": KgBrain()})
    rs = replay(events, new)
    new.close()
    s = summarize(rs)
    assert s.n == len(rs)
    assert 0.0 <= s.escalation_rate_new <= 1.0
    assert 0.0 <= s.escalation_rate_old <= 1.0
    text = render_summary(s)
    assert "replayed:" in text and "escalation rate" in text


def test_summarize_empty_is_zero():
    s = summarize([])
    assert s.n == 0
    assert s.mean_latency_delta_ms == 0.0


def test_replay_through_an_identical_router_reproduces_every_decision():
    # The gate's signal depends on whether a brain filled the result limit, so
    # replay has to use the limit the caller asked for, not the result count.
    def stack():
        return {"locus": LocusBrain(), "ompa": OmpaBrain(), "kg": KgBrain()}

    tel = InMemoryTelemetry()
    r = Router(stack(), telemetry=tel, log_queries=True)
    queries = ["Alice", "Acme", "who works at Acme", "brief me on Acme", "MTB protocol",
               "pricing", "fintech", "nothing matches this"]
    for limit in (1, 2, 5):
        for q in queries:
            r.recall(q, limit=limit)
    r.close()
    assert {e["limit"] for e in tel.events} == {1, 2, 5}
    assert len({e["escalated"] for e in tel.events}) == 2  # the stream has both outcomes

    new = Router(stack())
    rs = replay(tel.events, new)
    new.close()
    assert len(rs) == len(tel.events)
    assert not any(x.escalation_changed for x in rs)
    assert all(x.replayed["gate_signal"] == x.original["gate_signal"] for x in rs)


def test_replay_reads_the_limit_under_the_sqlite_column_name_too():
    new = Router({"locus": LocusBrain()})
    rs = replay([{"query": "Acme", "result_limit": 1}, {"query": "Acme", "limit": 2},
                 {"query": "Acme"}], new)
    new.close()
    assert [x.replayed["result_count"] for x in rs] == [1, 2, 2]  # default limit is 5; 2 match


def test_replay_refuses_events_of_different_schema_versions_unless_told_to():
    from cortex.telemetry import EVENT_SCHEMA_VERSION, schema_versions
    events = [{"query": "Acme", "schema_version": EVENT_SCHEMA_VERSION},
              {"query": "Acme", "schema_version": 2}, {"query": "Acme"}]
    assert schema_versions(events) == {1: 1, 2: 1, EVENT_SCHEMA_VERSION: 1}
    r = Router({"locus": LocusBrain()})
    try:
        with pytest.raises(ValueError, match="schema versions"):
            replay(events, r)
        assert len(replay(events, r, allow_mixed=True)) == 3
    finally:
        r.close()


def test_replay_of_older_events_says_what_is_not_comparable():
    r = Router({"locus": LocusBrain()})
    try:
        with pytest.warns(UserWarning, match="compare different quantities"):
            replay([{"query": "Acme", "schema_version": 2}], r)
        import warnings
        from cortex.telemetry import EVENT_SCHEMA_VERSION
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            replay([{"query": "Acme", "schema_version": EVENT_SCHEMA_VERSION}], r)
    finally:
        r.close()


def test_analyze_says_when_events_of_different_versions_are_mixed():
    from cortex.analysis import render_summary as render_analysis, summarize as analyze
    from cortex.telemetry import EVENT_SCHEMA_VERSION
    mixed = [{"intent": "factual", "schema_version": EVENT_SCHEMA_VERSION, "confidence": 0.5},
             {"intent": "factual", "schema_version": 2, "confidence": 0.9}]
    summary = analyze(mixed)
    assert summary["schema_versions"] == {2: 1, EVENT_SCHEMA_VERSION: 1}
    assert f"events of schema versions 2 (1), {EVENT_SCHEMA_VERSION} (1) are mixed" in render_analysis(summary)
    clean = render_analysis(analyze(mixed[:1]))
    assert "mixed" not in clean
