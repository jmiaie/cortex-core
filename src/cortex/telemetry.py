"""Decision telemetry: the substrate for tuning the gate and (later) training a
learned routing policy. Every recall emits one structured record.

Sinks must never raise into the hot path (the router guards calls) and must
not log raw query text unless explicitly opted in — by default we record a
hash plus length so traces are useful without leaking content.

Built-in sinks:
  - NullTelemetry           — drops everything
  - InMemoryTelemetry       — bounded ring buffer for tests / local inspection
  - JsonLinesTelemetry      — append-only JSONL on disk
  - SqliteTelemetry         — structured SQL store, queryable from analysis
  - FanoutTelemetry         — several of the above at once
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from pathlib import Path
from threading import Lock
from typing import Iterable, Iterator, Protocol, runtime_checkable


# What the confidence fields of an event mean. Events without the field are
# version 1.
#   1  `raw_confidence` was a margin over rank-only RRF scores before
#      escalation (0.0164 or 1.0) and top/(top+second) of brain weights after
#      it (0.5 to 1.0). No `gate_signal`.
#   2  `raw_confidence` is a support margin in [0, 1] on both paths, and
#      `gate_signal` records the first-tier signal the gate decided on.
#   3  `gate_signal` is the margin scaled by the winner's match strength
#      (`gate_evidence.top_strength`) when the brains report strength or
#      declare their matching lexical and the gate uses it
#      (`GateConfig.use_match_strength`): lower than in version 2 for the same
#      answers. The event carries the winner's strength but not each hit's, so
#      a signal cannot be recomputed under another setting from the event
#      alone. (`raw_confidence` after escalation is as in version 2.)
#   4  After escalation, brains that share a lineage add to an origin's
#      support when they agree on it (`consensus.LINEAGE_AGREEMENT`), so the
#      ranking and `raw_confidence` differ from version 3 wherever two brains
#      of one lineage answered. Unchanged without lineages.
# Do not fit a calibrator, train a gate or replay across versions:
# `schema_versions` counts what a set of events holds, and `replay` and
# `analyze` say so when it is mixed.
EVENT_SCHEMA_VERSION = 4

_log = logging.getLogger("cortex.telemetry")


def schema_versions(events: Iterable[dict]) -> dict[int, int]:
    """How many events there are of each schema version (an event without
    `schema_version` is version 1)."""
    counts: dict[int, int] = {}
    for ev in events:
        v = ev.get("schema_version") if isinstance(ev, dict) else None
        v = v if isinstance(v, int) and not isinstance(v, bool) else 1
        counts[v] = counts.get(v, 0) + 1
    return dict(sorted(counts.items()))


@runtime_checkable
class Telemetry(Protocol):
    def record(self, event: dict) -> None: ...


class NullTelemetry:
    """Default sink: records nothing."""

    def record(self, event: dict) -> None:  # noqa: D401
        return None


class FanoutTelemetry:
    """Sends every event to each of several sinks. A sink that raises does
    not stop the others from receiving it."""

    def __init__(self, *sinks: Telemetry):
        self.sinks = list(sinks)

    def record(self, event: dict) -> None:
        for sink in self.sinks:
            try:
                sink.record(event)
            except Exception:
                _log.exception("telemetry sink %s failed", type(sink).__name__)

    def close(self) -> None:
        for sink in self.sinks:
            close = getattr(sink, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    _log.exception("closing telemetry sink %s failed", type(sink).__name__)


class InMemoryTelemetry:
    """Bounded ring buffer, useful for tests and local inspection."""

    def __init__(self, capacity: int = 1000):
        self.capacity = capacity
        self.events: list[dict] = []

    def record(self, event: dict) -> None:
        self.events.append(event)
        if len(self.events) > self.capacity:
            del self.events[0]


class JsonLinesTelemetry:
    """Append-only JSONL file. Safe to share across threads; cross-process
    appends rely on the OS's small-write atomicity (lines up to PIPE_BUF)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

    def record(self, event: dict) -> None:
        line = json.dumps(event, default=str, ensure_ascii=False) + "\n"
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line)


class SqliteTelemetry:
    """SQLite-backed sink. One row per recall event; complex fields are stored
    as JSON blobs for ad-hoc inspection. Uses a single shared connection with
    WAL + a serializing lock — adequate for a single-process router; pair with
    a dedicated writer for higher concurrency."""

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS events (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        ts              REAL NOT NULL,
        query_hash      TEXT NOT NULL,
        query_len       INTEGER NOT NULL,
        intent          TEXT NOT NULL,
        plan_mode       TEXT NOT NULL,
        plan_reason     TEXT,
        plan_brains     TEXT,          -- JSON list
        brains_called   TEXT,          -- JSON list
        brain_outcomes  TEXT,          -- JSON list of dicts
        escalated       INTEGER NOT NULL,
        confidence      REAL,
        raw_confidence  REAL,
        gate_signal     REAL,          -- first-tier signal the gate decided on
        result_limit    INTEGER,       -- the limit the caller asked for
        principal       TEXT,          -- who the recall ran as; NULL if anonymous
        schema_version  INTEGER,       -- see EVENT_SCHEMA_VERSION; NULL = version 1
        result_count    INTEGER,
        conflict_count  INTEGER,
        injection_count INTEGER,
        latency_ms      REAL,
        query           TEXT           -- nullable; populated iff log_queries
    );
    CREATE INDEX IF NOT EXISTS events_ts ON events (ts);
    CREATE INDEX IF NOT EXISTS events_intent ON events (intent);
    """
    # Columns added after the first release, in the order they were added.
    _ADDED = (("gate_signal", "REAL"), ("result_limit", "INTEGER"), ("principal", "TEXT"),
              ("schema_version", "INTEGER"))

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.executescript(self._SCHEMA)
        self._migrate()
        try:
            self._conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            pass
        self._conn.commit()

    def _columns(self) -> set[str]:
        return {row[1] for row in self._conn.execute("PRAGMA table_info(events)")}

    def _migrate(self) -> None:
        """Add columns that a database created by an older version lacks. Old
        rows read NULL. Must not raise: a read-only or locked database, or
        another process adding the column at the same moment, leaves the sink
        usable, writing only the columns the table has."""
        for column, decl in self._ADDED:
            try:
                if column not in self._columns():
                    self._conn.execute(f"ALTER TABLE events ADD COLUMN {column} {decl}")
            except sqlite3.DatabaseError:
                pass
        try:
            have = self._columns()
        except sqlite3.DatabaseError:
            have = set()
        self._present = [column for column, _ in self._ADDED if column in have]

    def record(self, event: dict) -> None:
        fields = [
            ("ts", float(event.get("ts", 0.0))),
            ("query_hash", str(event.get("query_hash", ""))),
            ("query_len", int(event.get("query_len", 0))),
            ("intent", str(event.get("intent", ""))),
            ("plan_mode", str(event.get("plan_mode", ""))),
            ("plan_reason", event.get("plan_reason")),
            ("plan_brains", json.dumps(event.get("plan_brains", []), default=str)),
            ("brains_called", json.dumps(event.get("brains_called", []), default=str)),
            ("brain_outcomes", json.dumps(event.get("brain_outcomes", []), default=str)),
            ("escalated", 1 if event.get("escalated") else 0),
            ("confidence", event.get("confidence")),
            ("raw_confidence", event.get("raw_confidence")),
            ("result_count", event.get("result_count")),
            ("conflict_count", event.get("conflict_count")),
            ("injection_count", event.get("injection_count")),
            ("latency_ms", event.get("latency_ms")),
            ("query", event.get("query")),
        ]
        added = {"gate_signal": event.get("gate_signal"),
                 "result_limit": event.get("limit"),
                 "principal": event.get("principal"),
                 "schema_version": event.get("schema_version")}
        fields += [(column, added[column]) for column in self._present]
        columns = ", ".join(name for name, _ in fields)
        marks = ", ".join("?" for _ in fields)
        with self._lock:
            self._conn.execute(
                f"INSERT INTO events ({columns}) VALUES ({marks})",
                [value for _, value in fields],
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def query(self, sql: str, params: Iterable = ()) -> list[tuple]:
        with self._lock:
            return list(self._conn.execute(sql, tuple(params)))


def query_fingerprint(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()[:12]


def load_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield events from a JSONL telemetry file. Skips malformed lines."""
    p = Path(path)
    if not p.exists():
        return
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue
