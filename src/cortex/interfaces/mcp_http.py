"""MCP over HTTP: the `POST /mcp` route of `cortex.server`.

This is the "streamable HTTP" transport with the simplest legal behaviour:
every POST carries one JSON-RPC message (or, for the revisions that had them,
a batch) and is answered with one `application/json` body, `202 Accepted`
with no body for messages that need no answer. The server never opens an SSE
stream and sends nothing unprompted, so `GET /mcp` is `405`. It issues no
`Mcp-Session-Id`: nothing is remembered between requests, which is also why
any number of cortex processes can sit behind one load balancer.

Who the caller is: the bearer token, as for `/recall`. The `principal` of a
call is whoever the token was issued to; the tool takes no `principal`
argument. With no auth configured the call runs with no principal.

Authentication here is the static bearer token that `cortex.auth` has always
provided, which the MCP specification leaves to the deployment ("custom
authentication"). It is not the OAuth 2.1 flow the specification describes
for public servers, so a client that insists on OAuth discovery will not
work; one that can send a header will. Put the endpoint behind TLS.

Browser protection. The specification requires an `Origin` check against DNS
rebinding. No browser client is expected, so any request that carries an
`Origin` header is refused with 403 unless that origin is listed in
`allowed_origins` (compared whole, ignoring case: scheme, host and port). When the server listens on a loopback address with no auth,
the `Host` header must also name a loopback host, which closes the same hole
for requests that carry no `Origin`. Behind a proxy that forwards the public
host name, list that name in `allowed_hosts`: when any are listed, the Host
check applies whatever the server listens on or whether auth is on, and
loopback names stay allowed.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import re
import threading
from typing import Optional

from ..validation import MAX_BODY_BYTES, BodyError
from .mcp_protocol import (BUSY, HEADER_MISMATCH, INVALID_REQUEST, MAX_BATCH, PARSE_ERROR,
                           ROUTING_HEADERS, VERSION_HEADER, McpServer, Session, error_response,
                           http_status, progress_token)

log = logging.getLogger("cortex.mcp")

PATH = "/mcp"
MAX_CONCURRENT = 64
# A Host header value: a name or IPv4 address, or a bracketed IPv6 address,
# then an optional port. Anything else is not one.
_HOST = re.compile(r"(?:\[([0-9A-Fa-f:.]+)\]|([A-Za-z0-9.-]+))(?::[0-9]{1,5})?")
_DRAIN_OVERSIZED = 8 * MAX_BODY_BYTES


class McpHttpMixin:
    """The `/mcp` route. Mixed into the handler of `cortex.server`, whose
    request helpers (`_authenticate`, `_json`, ...) it uses."""

    mcp: "McpServer | None" = None                 # injected; None disables /mcp
    mcp_allowed_origins: frozenset[str] = frozenset()
    mcp_allowed_hosts: frozenset[str] = frozenset()
    # How many /mcp requests may be in progress at once (a per-server
    # BoundedSemaphore of MAX_CONCURRENT, set up when the handler is bound).
    # One thread serves each connection, so without a limit a burst puts more
    # recalls into the router than its worker pool can run, and the time they
    # spend queued counts against every brain's timeout: they would come back
    # as empty answers. Past the limit a request is told to retry (503).
    mcp_slots: "threading.BoundedSemaphore | None" = None

    # ── methods other than POST ─────────────────────────────────────────

    def _mcp_method_not_allowed(self) -> None:
        self._json(405, {"error": "this endpoint takes POST only"},   # type: ignore[attr-defined]
                   headers={"Allow": "POST"})

    # ── POST /mcp ───────────────────────────────────────────────────────

    def _mcp_post(self) -> None:
        refusal = self._mcp_browser_check()
        if refusal is not None:
            self._mcp_refuse(403, INVALID_REQUEST, refusal, None)
            self._discard_body()          # type: ignore[attr-defined]
            return
        ok, principal = self._authenticate()          # type: ignore[attr-defined]
        if not ok:
            return
        media = self._mcp_media_problem()
        if media is not None:
            self._mcp_refuse(media[0], INVALID_REQUEST, media[1], principal)
            self._discard_body()          # type: ignore[attr-defined]
            return
        ok, payload = self._mcp_read(principal)
        if not ok:
            return
        # Only a call to the tool costs a recall; the handshake and the
        # listing are free, and a batch pays for every call in it.
        calls = count_tool_calls(payload)
        if calls and not self._charge(principal, calls, answer=self._mcp_rate_limited):  # type: ignore[attr-defined]
            return
        if self.mcp_slots is not None and not self.mcp_slots.acquire(blocking=False):
            log.warning("POST %s -> 503 too many requests in progress (principal=%s)", PATH,
                        principal)
            self._json(503, error_response(None, BUSY, "Server busy: too many requests in "
                                                       "progress, retry shortly"),  # type: ignore[attr-defined]
                       headers={"Retry-After": "1"})
            return
        try:
            self._mcp_answer(payload, principal)
        finally:
            if self.mcp_slots is not None:
                self.mcp_slots.release()

    def _mcp_answer(self, payload: object, principal: Optional[str]) -> None:
        version_headers = self.headers.get_all(VERSION_HEADER) or []    # type: ignore[attr-defined]
        if len(version_headers) > 1:
            self._mcp_refuse(400, HEADER_MISMATCH,
                             f"{VERSION_HEADER} header appears more than once", principal)
            return
        session = Session.for_http(version_headers[0] if version_headers else None)
        routing = {name: self.headers.get_all(name) or []            # type: ignore[attr-defined]
                   for name in ROUTING_HEADERS}
        stream = _EventStream(self) if self._mcp_may_stream(payload) else None
        try:
            answer = self.mcp.handle(payload, session=session,          # type: ignore[union-attr]
                                     principal=principal, headers=routing,
                                     notify=stream.send if stream is not None else None)
        except BaseException:
            # `McpServer.handle` answers its own failures; this is the net
            # under it, and a handler thread that died without answering would
            # leave the client with a dropped connection. No detail.
            log.exception("MCP request failed (principal=%s)", principal)
            failure = error_response(payload.get("id") if isinstance(payload, dict) else None,
                                     -32603, "Internal error")
            if stream is not None and stream.started:
                # The 200 and the event stream are already on the wire: the
                # failure goes into the stream, never as a second response.
                stream.finish(failure)
            else:
                self._json(500, failure)                          # type: ignore[attr-defined]
            return
        if stream is not None and stream.started:
            if isinstance(answer, dict) and "error" in answer:
                log.warning("MCP event stream ended with an error: %s (principal=%s)",
                            answer["error"].get("message"), principal)
            stream.finish(answer)
            return
        if answer is None:
            self._mcp_accepted()
            return
        status = (http_status(answer, session)
                  if isinstance(answer, dict) else 200)
        if status >= 400:
            log.info("MCP -> %d %s (principal=%s)", status,
                     answer["error"].get("message"), principal)
        self._json(status, answer)                    # type: ignore[attr-defined]

    def _mcp_may_stream(self, payload: object) -> bool:
        """Whether this request may be answered as an event stream: progress
        is on, it is one `tools/call` with a usable progress token, and the
        client's `Accept` names `text/event-stream` itself (not `*/*`: a
        client that did not ask for a stream is not given one)."""
        if not getattr(self.mcp, "progress", False) or not isinstance(payload, dict):
            return False
        if payload.get("method") != "tools/call" or "id" not in payload:
            return False
        if progress_token(payload.get("params")) is None:
            return False
        return accepts_event_stream(self.headers.get_all("Accept") or [])   # type: ignore[attr-defined]

    def _mcp_rate_limited(self, wait_s: float) -> None:
        from ..limits import retry_after_header
        self._json(429, error_response(None, BUSY, "Rate limit exceeded, or too many requests "   # type: ignore[attr-defined]
                                                   "running at once; retry after the number of "
                                                   "seconds in Retry-After"),
                   headers={"Retry-After": retry_after_header(wait_s)})

    def _mcp_accepted(self) -> None:
        self._count(202)                              # type: ignore[attr-defined]
        self.send_response(202)                       # type: ignore[attr-defined]
        self.send_header("Content-Length", "0")       # type: ignore[attr-defined]
        self.end_headers()                            # type: ignore[attr-defined]

    def _mcp_refuse(self, status: int, code: int, message: str,
                    principal: Optional[str]) -> None:
        log.warning("POST %s -> %d %s (principal=%s, client=%s)", PATH, status,
                    message, principal, self.client_address[0])    # type: ignore[attr-defined]
        self._json(status, error_response(None, code, message))   # type: ignore[attr-defined]

    def _mcp_read(self, principal: Optional[str]) -> tuple[bool, object]:
        try:
            raw = self._read_body()                       # type: ignore[attr-defined]
        except BodyError as e:
            if e.status == 413:
                self._mcp_refuse(413, INVALID_REQUEST, e.message, principal)
                self._discard_body(_DRAIN_OVERSIZED)      # type: ignore[attr-defined]
            else:
                self.close_connection = True              # type: ignore[attr-defined]
                self._mcp_refuse(e.status, INVALID_REQUEST, e.message, principal)
            return False, None
        try:
            return True, json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            self._mcp_refuse(400, PARSE_ERROR, "Parse error", principal)
            return False, None

    # ── checks ──────────────────────────────────────────────────────────

    def _mcp_browser_check(self) -> Optional[str]:
        """Why this request looks like it came from a web page, or None."""
        origins = self.headers.get_all("Origin") or []      # type: ignore[attr-defined]
        if origins:
            if len(origins) > 1 or origins[0].strip().lower() not in self.mcp_allowed_origins:
                return "this Origin is not allowed"
            return None
        if self.mcp_allowed_hosts or (self.auth is None and self._bound_to_loopback()):  # type: ignore[attr-defined]
            hosts = self.headers.get_all("Host") or []          # type: ignore[attr-defined]
            if len(hosts) != 1 or not self._host_allowed(hosts[0]):
                return "this Host is not allowed"
        return None

    def _host_allowed(self, value: str) -> bool:
        name = _host_name(value)
        return name is not None and (_is_loopback(name) or name in self.mcp_allowed_hosts)

    def _bound_to_loopback(self) -> bool:
        try:
            return _is_loopback(self.server.server_address[0])    # type: ignore[attr-defined]
        except Exception:
            return False

    def _mcp_media_problem(self) -> Optional[tuple[int, str]]:
        """(status, message) when the request's media types are not ones this
        endpoint speaks, else None. A missing header is taken as fine."""
        kind = self.headers.get("Content-Type") or "application/json"   # type: ignore[attr-defined]
        if kind.split(";")[0].strip().lower() != "application/json":
            return 415, "Content-Type must be application/json"
        accept = ",".join(self.headers.get_all("Accept") or [])   # type: ignore[attr-defined]
        if accept.strip():
            kinds = [part.split(";")[0].strip().lower() for part in accept.split(",")]
            if not any(k in ("*/*", "application/*", "application/json") for k in kinds):
                return 406, "this endpoint answers with application/json; Accept must allow it"
        return None


def _host_name(value: str) -> Optional[str]:
    """The host part of a Host header value, lower-cased and without a port,
    or None if the value is not a well-formed one."""
    m = _HOST.fullmatch(value.strip())
    if m is None:
        return None
    return (m.group(1) or m.group(2)).lower()


def _is_loopback(host: str) -> bool:
    """Whether `host` is `localhost` or a loopback address of either family
    (all of 127.0.0.0/8, ::1). A trailing dot or any other name is not."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def count_tool_calls(payload: object) -> int:
    """How many recalls a POST can cause: the `tools/call` requests in it, one
    or as many as are in a batch, at most `MAX_BATCH` however large the batch
    (a batch larger than that is refused whole, and must not leave a debt
    that is as large as the attacker wrote it). A `tools/call` with no `id` is
    a notification, which is never answered or run."""
    messages = payload if isinstance(payload, list) else [payload]
    calls = sum(1 for m in messages
                if isinstance(m, dict) and m.get("method") == "tools/call" and "id" in m)
    return min(calls, MAX_BATCH)


def accepts_event_stream(accept_headers: list[str]) -> bool:
    """Whether an `Accept` header lists `text/event-stream` by name with a
    quality above zero."""
    for header in accept_headers:
        for part in str(header).split(","):
            media, _, params = part.partition(";")
            if media.strip().lower() != "text/event-stream":
                continue
            quality = 1.0
            for param in params.split(";"):
                name, _, value = param.partition("=")
                if name.strip().lower() == "q":
                    try:
                        quality = float(value.strip())
                    except ValueError:
                        quality = 0.0
            if quality > 0:
                return True
    return False


# How long one write to an event stream may take. Progress is worth nothing
# late, and its writer is the recall's own thread: a client that is not reading
# must not hold the call up (its time would count against the deadline).
_EVENT_WRITE_TIMEOUT_S = 1.0


class _EventStream:
    """The answer to one `tools/call` as server-sent events: each progress
    notification, then the response, each as `event: message`, then the
    connection closes (HTTP/1.0: the body is delimited by the close).

    Nothing is sent until the first notification, so a call that sends none,
    and every error found before the tool runs, is answered as plain JSON
    with its own status code. Once started, everything goes into the stream.
    No event ids: an id invites a client to resume a broken stream with a GET
    this server does not serve. A write that fails or stalls ends the stream:
    nothing more is sent, the final answer included, and the connection is
    closed, so the client sees a stream that ended without a response and
    not a half-written one."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.started = False
        self.dead = False

    def send(self, message: dict) -> None:
        if self.dead:
            return
        handler = self._handler
        try:
            handler.connection.settimeout(_EVENT_WRITE_TIMEOUT_S)
            if not self.started:
                self.started = True
                handler.close_connection = True
                handler._count(200)
                handler.send_response(200)
                handler.send_header("Content-Type", "text/event-stream")
                handler.send_header("Cache-Control", "no-cache, no-transform")
                handler.send_header("X-Accel-Buffering", "no")
                handler.send_header("Connection", "close")
                handler.end_headers()
            # ASCII-only JSON on one line: nothing a client chose (the token)
            # can break the framing.
            data = json.dumps(message, separators=(",", ":"), default=str)
            handler.wfile.write(b"event: message\ndata: " + data.encode("ascii") + b"\n\n")
            handler.wfile.flush()
        except (OSError, ValueError):
            self.dead = True
        finally:
            try:
                handler.connection.settimeout(handler.timeout)
            except OSError:
                pass

    def finish(self, answer: object) -> None:
        """The last event: the response (or the error that takes its place)."""
        if answer is not None:
            self.send(answer)           # type: ignore[arg-type]
        self._handler.close_connection = True
