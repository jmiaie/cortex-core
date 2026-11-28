"""Server-sent events extension to the HTTP server: stream recall progress.

`POST /recall/stream` returns a `text/event-stream` body emitting one event
for the initial cheap-tier response, plus a second event if escalation runs
in the background and the upgrade lands. Connection closes once the upgrade
is delivered or the gate decides not to escalate.

Designed to compose with the existing `cortex.server` — drop-in subclass
that adds the streaming route without touching the JSON endpoints. It
authenticates and validates requests exactly as `/recall` does.
"""
from __future__ import annotations

import json
from http.server import HTTPServer
from threading import Thread

from .auth import TokenAuth
from .authz import UnauthorizedMode
from .prometheus import PrometheusTelemetry
from .router.router import Response
from .limits import ServerLimits
from .server import CortexHandler, CortexServer, _bound_handler, _server_kwargs


def _sse_frame(event: str, data: dict) -> bytes:
    payload = json.dumps(data, default=str)
    return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")


def _response_to_payload(resp: Response) -> dict:
    return {
        "phase": resp.phase,
        "intent": resp.intent,
        "confidence": resp.confidence,
        "raw_confidence": resp.raw_confidence,
        "gate_signal": resp.gate_signal,
        "principal": resp.principal,
        "escalated": resp.escalated,
        "brains_called": resp.brains_called,
        "latency_ms": resp.latency_ms,
        "results": [
            {"text": r.text, "origin": r.origin, "brain": r.brain,
             "trust": r.metadata.get("trust")}
            for r in resp.results
        ],
        "corroboration": resp.corroboration,
        "conflicts": resp.conflicts,
    }


class StreamingHandler(CortexHandler):
    # /recall/stream has always taken the principal from the body when there
    # is no auth. /recall, which this handler also serves, never has.
    serves_body_principal_route = True

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/recall/stream":
            return super().do_POST()
        request = self._recall_request(body_principal_without_auth=True)
        if request is None:
            return
        query = request.pop("query")
        principal = request["principal"]
        try:
            stream = self.router.recall_streaming(query, **request)
        except UnauthorizedMode as e:
            self._refuse(403, str(e), principal)
            return
        except Exception as e:  # last-resort safety net
            self._json(500, self._internal_error(e, principal))
            return

        self._count(200)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        # Initial event.
        self.wfile.write(_sse_frame("initial", _response_to_payload(stream.initial)))
        self.wfile.flush()
        # Upgrade (if any).
        if stream.upgrade is not None:
            try:
                upgraded = stream.upgrade.result(timeout=30)
                self.wfile.write(_sse_frame("upgrade", _response_to_payload(upgraded)))
            except Exception as e:
                self.wfile.write(_sse_frame("error", self._internal_error(e, principal)))
        # End-of-stream marker.
        self.wfile.write(b"event: done\ndata: {}\n\n")
        self.wfile.flush()


def _bound_streaming_handler(router, metrics: PrometheusTelemetry | None = None,
                             auth: TokenAuth | None = None, mcp=None,
                             allowed_origins=(), allowed_hosts=(),
                             limits: ServerLimits | None = None) -> type[StreamingHandler]:
    return _bound_handler(router, metrics, auth, base=StreamingHandler, mcp=mcp,
                          allowed_origins=allowed_origins, allowed_hosts=allowed_hosts,
                          limits=limits)


def serve_streaming(router, host: str = "127.0.0.1", port: int = 8765,
                    metrics: PrometheusTelemetry | None = None,
                    auth: TokenAuth | None = None, mcp=None,
                    allowed_origins=(), allowed_hosts=(),
                    limits: ServerLimits | None = None) -> None:
    """Block, serving the router with the streaming endpoint enabled."""
    httpd = CortexServer((host, port), _bound_streaming_handler(
        router, metrics, auth, mcp, allowed_origins, allowed_hosts, limits),
        **_server_kwargs(limits, metrics))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def serve_streaming_background(router, host: str = "127.0.0.1", port: int = 0,
                               metrics: PrometheusTelemetry | None = None,
                               auth: TokenAuth | None = None, mcp=None,
                               allowed_origins=(), allowed_hosts=(),
                               limits: ServerLimits | None = None,
                               ) -> tuple[HTTPServer, int]:
    httpd = CortexServer((host, port), _bound_streaming_handler(
        router, metrics, auth, mcp, allowed_origins, allowed_hosts, limits),
        **_server_kwargs(limits, metrics))
    Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, httpd.server_address[1]


def parse_sse(stream) -> list[dict]:
    """Parse an SSE response body into a list of {event, data} dicts.

    Helpful for tests and downstream tooling that doesn't already speak SSE.
    """
    events: list[dict] = []
    current_event: str | None = None
    data_lines: list[str] = []

    def _flush():
        if current_event is None and not data_lines:
            return
        raw = "\n".join(data_lines)
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"_raw": raw}
        events.append({"event": current_event or "message", "data": parsed})

    for line in stream:
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        line = line.rstrip("\n").rstrip("\r")
        if line == "":
            _flush()
            current_event = None
            data_lines = []
            continue
        if line.startswith("event:"):
            current_event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:"):].lstrip())
    _flush()
    return events
