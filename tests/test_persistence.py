import json
from pathlib import Path

from cortex import Router
from cortex.adapters.locus import LocusBrain
from cortex.analysis import render_summary, summarize
from cortex.telemetry import (
    InMemoryTelemetry,
    JsonLinesTelemetry,
    SqliteTelemetry,
    load_jsonl,
)


def test_jsonl_appends_one_event_per_recall(tmp_path: Path):
    sink = JsonLinesTelemetry(tmp_path / "events.jsonl")
    r = Router({"locus": LocusBrain()}, telemetry=sink)
    r.recall("Alice")
    r.recall("Bob")
    r.close()
    events = list(load_jsonl(tmp_path / "events.jsonl"))
    assert len(events) == 2
    assert all("query_hash" in e for e in events)
    assert all("query" not in e for e in events)  # query text not persisted by default


def test_jsonl_skips_malformed_lines(tmp_path: Path):
    p = tmp_path / "mixed.jsonl"
    p.write_text(json.dumps({"intent": "factual"}) + "\nnot-json\n" +
                 json.dumps({"intent": "relational"}) + "\n")
    events = list(load_jsonl(p))
    assert [e["intent"] for e in events] == ["factual", "relational"]


def test_sqlite_persists_and_queries(tmp_path: Path):
    sink = SqliteTelemetry(tmp_path / "tel.db")
    r = Router({"locus": LocusBrain()}, telemetry=sink)
    r.recall("Alice", gate="force_fanout")
    r.recall("Bob")
    r.close()
    rows = sink.query("SELECT intent, escalated FROM events ORDER BY id")
    assert len(rows) == 2
    assert {row[0] for row in rows} <= {"factual", "relational", "ambiguous"}
    sink.close()


def test_summarize_collates_intent_and_brain_stats():
    tel = InMemoryTelemetry()
    r = Router({"locus": LocusBrain()}, telemetry=tel)
    for q in ["Alice", "who works at Acme", "tell me about Acme"]:
        r.recall(q)
    r.close()
    summary = summarize(tel.events)
    assert summary["total_events"] == 3
    assert len(summary["by_intent"]) >= 1
    locus = [b for b in summary["by_brain"] if b.brain == "locus"][0]
    assert locus.calls >= 1
    text = render_summary(summary)
    assert "by intent" in text and "by brain" in text and "locus" in text
