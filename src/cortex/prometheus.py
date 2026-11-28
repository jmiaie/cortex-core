"""Prometheus-formatted metrics sink.

Drops in as a telemetry sink so it composes with the others (JsonLines for
durable history, Sqlite for ad-hoc queries, Prometheus for live monitoring).
`render()` emits text in the Prometheus 0.0.4 exposition format; the HTTP
layer exposes it under `GET /metrics`.

Histogram buckets are intentionally fixed for the common case; override
`PrometheusTelemetry.LATENCY_BUCKETS` before recording if your latency
distribution lives on a different scale.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from threading import Lock


_LATENCY_BUCKETS: tuple[float, ...] = (1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000)


class PrometheusTelemetry:
    LATENCY_BUCKETS: tuple[float, ...] = _LATENCY_BUCKETS

    def __init__(self) -> None:
        self._lock = Lock()
        self._counters: dict[tuple[str, tuple], int] = defaultdict(int)
        self._lat_buckets: dict[float, int] = defaultdict(int)
        self._lat_count = 0
        self._lat_sum = 0.0
        self._gauges: dict[str, Callable[[], float]] = {}

    # Telemetry sink contract.
    def record(self, event: dict) -> None:
        with self._lock:
            intent = str(event.get("intent", "unknown"))
            principal = str(event.get("principal") or "anonymous")
            self._counters[("recall_total",
                            (("intent", intent), ("principal", principal)))] += 1
            if event.get("escalated"):
                self._counters[("recall_escalated_total",
                                (("intent", intent),))] += 1
            for o in event.get("brain_outcomes", []) or []:
                brain = str(o.get("brain", "unknown"))
                status = str(o.get("status", "unknown"))
                self._counters[("brain_call_total",
                                (("brain", brain), ("status", status)))] += 1
                rejected = int(o.get("rejected", 0) or 0)
                if rejected:
                    self._counters[("brain_rejected_total",
                                    (("brain", brain),))] += rejected
            conflicts = int(event.get("conflict_count", 0) or 0)
            if conflicts:
                self._counters[("conflicts_total", ())] += conflicts
            injections = int(event.get("injection_count", 0) or 0)
            if injections:
                self._counters[("injection_detected_total", ())] += injections
            lat = event.get("latency_ms")
            if isinstance(lat, (int, float)):
                self._observe_latency(float(lat))

    def record_http(self, route: str, code: int) -> None:
        """Count an HTTP response by route and status. This is where requests
        the router never saw show up: rejected tokens, bad requests, errors."""
        with self._lock:
            self._counters[("http_responses_total",
                            (("route", route), ("code", str(code))))] += 1

    def record_rate_limited(self, principal: str | None) -> None:
        """A recall refused by the rate limiter. Labelled by principal, which a
        token holder cannot invent; with no auth, `anonymous`. Never by
        address: an outsider could make that unbounded."""
        with self._lock:
            self._counters[("rate_limited_total",
                            (("principal", str(principal or "anonymous")),))] += 1

    def record_concurrency_limited(self, principal: str | None) -> None:
        """A recall refused because its caller already had as many running as
        `max_inflight_per_caller` allows. Labelled like the rate limit."""
        with self._lock:
            self._counters[("concurrency_limited_total",
                            (("principal", str(principal or "anonymous")),))] += 1

    def record_connection(self, event: str) -> None:
        """A connection the server turned away (`refused`), cut to make room
        for another (`evicted`), cut for taking too long to send its request
        (`deadline`), or an accept that failed for want of file descriptors
        (`accept_error`)."""
        with self._lock:
            self._counters[("connection_events_total", (("event", str(event)),))] += 1

    def record_tokens_reload(self, result: str) -> None:
        """A tokens file that was applied (`ok`), or a distinct one that was
        refused (`error`)."""
        with self._lock:
            self._counters[("tokens_reload_total", (("result", str(result)),))] += 1

    def add_gauge(self, name: str, read: "Callable[[], float]") -> None:
        """A value read at scrape time, such as the connections open now. A
        reader that raises is left out of that scrape."""
        with self._lock:
            self._gauges[name] = read

    def render(self) -> str:
        with self._lock:
            gauges = dict(self._gauges)
        out = self._render_counters()
        lines: list[str] = []
        for name in sorted(gauges):
            try:
                value = float(gauges[name]())
            except Exception:
                continue
            lines.append(f"# TYPE cortex_{name} gauge")
            lines.append(f"cortex_{name} {value:g}")
        return out + ("\n".join(lines) + "\n" if lines else "")

    def _render_counters(self) -> str:
        with self._lock:
            lines: list[str] = []
            grouped: dict[str, list[tuple[tuple, int]]] = defaultdict(list)
            for (metric, labels), v in self._counters.items():
                grouped[metric].append((labels, v))
            for metric in sorted(grouped):
                lines.append(f"# TYPE cortex_{metric} counter")
                for labels, v in grouped[metric]:
                    if labels:
                        lbl = ",".join(f'{k}="{_escape(val)}"' for k, val in labels)
                        lines.append(f"cortex_{metric}{{{lbl}}} {v}")
                    else:
                        lines.append(f"cortex_{metric} {v}")
            lines.append("# TYPE cortex_recall_latency_ms histogram")
            for b in self.LATENCY_BUCKETS:
                lines.append(
                    f'cortex_recall_latency_ms_bucket{{le="{b}"}} '
                    f'{self._lat_buckets[b]}')
            lines.append(
                f'cortex_recall_latency_ms_bucket{{le="+Inf"}} '
                f'{self._lat_buckets[float("inf")]}')
            lines.append(f"cortex_recall_latency_ms_sum {self._lat_sum}")
            lines.append(f"cortex_recall_latency_ms_count {self._lat_count}")
            return "\n".join(lines) + "\n"

    def _observe_latency(self, lat: float) -> None:
        self._lat_count += 1
        self._lat_sum += lat
        for b in self.LATENCY_BUCKETS:
            if lat <= b:
                self._lat_buckets[b] += 1
        self._lat_buckets[float("inf")] += 1


def _escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
