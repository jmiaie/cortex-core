"""Minimal HTTP server exposing the router via JSON.

Stdlib only. Endpoints:
  GET  /health  -> {"ok": true}          always open (liveness probes)
  GET  /tools   -> [tool_schema]         MCP-compatible
  GET  /metrics -> Prometheus text       when metrics are configured
  POST /recall  -> handle_recall(body)
  POST /mcp     -> the MCP server (see cortex.interfaces.mcp_http); only when
                   the server is started with `mcp=McpServer(router)`

Authentication is optional. Pass `auth=TokenAuth(...)` (see `cortex.auth`) and
every endpoint except /health requires `Authorization: Bearer <token>`; the
request then runs as the principal that token was issued to, and a different
`principal` in the body is refused. /metrics, which shows every tenant's
traffic, additionally requires an admin principal.

Without `auth` the server trusts its network: anyone who can reach it can
call it. /recall then runs with no principal, as it always has. Use that only
on localhost or behind something that authenticates.

Limits: a body of at most 1 MiB, a query of at most 8192 characters, `limit`
from 1 to 100. Each connection gets its own thread, so a slow or silent
client holds up only itself. The 30 second socket timeout is a per-read idle
timeout: a client that goes quiet is dropped, one that trickles bytes is not,
unless the server has a connection cap (`CortexServer(max_connections=N)`,
`cortex.limits.ServerLimits`), which also cuts a request that takes over 20
seconds to arrive and makes room for a new connection by cutting the oldest
one still sending its request (see `CortexServer`). Without a cap, which is
what a server built in code has unless it is given `limits`, none of that
applies. `limits` can also rate limit recalls per caller (429).

What an operator can see: every response is counted by route and status in
the Prometheus sink when one is configured (`cortex_http_responses_total`),
and rejections and failures are logged through the `cortex.server` logger
(the exception text of a 500 goes to the log, never to the client). Tokens
are never logged.

Either way this server speaks plain HTTP. Put TLS in front (nginx, envoy)
for anything that leaves the machine.
"""
from __future__ import annotations

import json
import logging
import errno
import re
import socket
import threading
import time
import warnings
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from collections.abc import Callable, Iterable
from threading import Thread
from typing import Optional

from .auth import TokenAuth
from .authz import UnauthorizedMode, allow_all
from .interfaces import mcp_http
from .interfaces.mcp_http import McpHttpMixin
from .interfaces.mcp_protocol import McpServer
from .interfaces.mcp_server import handle_recall, tool_schema
from .limits import (InFlight, LogThrottle, RateLimiter, ServerLimits, client_key,
                     retry_after_header)
from .prometheus import PrometheusTelemetry
from .router.router import Router
from .validation import (MAX_BODY_BYTES, MAX_LIMIT, MAX_PRINCIPAL_CHARS,  # noqa: F401
                         MAX_QUERY_CHARS, BadRequest, BodyError, parse_recall)

log = logging.getLogger("cortex.server")

# A request refused before its body is needed still has that body on its way.
# After answering, a small one is read and dropped so the client sees the
# answer; a large one is left unread and the connection closed.
_DRAIN_BYTES = 64 * 1024
# An oversized body from a caller we would otherwise have served is read and
# dropped up to this size, so the client sees the 413 instead of a broken
# pipe. Beyond it the connection is closed.
_DRAIN_OVERSIZED_BYTES = 8 * MAX_BODY_BYTES
_DRAIN_TIMEOUT_S = 5
# The longest chunk-size line or trailer line of a chunked body that is read.
_CHUNK_LINE_MAX = 256
SOCKET_TIMEOUT_S = 30
_ROUTES = ("/health", "/tools", "/metrics", "/recall", "/recall/stream", "/mcp")
class CortexHandler(McpHttpMixin, BaseHTTPRequestHandler):
    router: Router = None  # type: ignore[assignment]
    metrics: "PrometheusTelemetry | None" = None  # injected; None disables /metrics
    auth: "TokenAuth | None" = None               # injected; None trusts the network
    # Recalls per caller (`cortex.limits`), injected; None does not limit.
    limiter: "RateLimiter | None" = None
    # Refusals by the limiter are logged at most once per caller per interval.
    limit_log: "LogThrottle | None" = None
    # Requests one caller may have running at once; None does not limit.
    inflight: "InFlight | None" = None
    _inflight_key: "tuple | None" = None
    # Socket timeout for reading a request (StreamRequestHandler applies it).
    timeout = SOCKET_TIMEOUT_S
    # HTTP/1.0, deliberately: every response closes its connection. That is
    # what makes it safe to answer a request without having read its body
    # (a refused one, a 404, a 405): a body left unread cannot be taken for the
    # next request. Turning on HTTP/1.1 keep-alive needs every such path to
    # drain or close first.
    # Whether this handler serves a route that, without auth, takes the
    # principal from the request body. /recall never has; /recall/stream
    # always has. Decides which startup warnings apply.
    serves_body_principal_route = False

    # ── routes ───────────────────────────────────────────────────────────

    def do_GET(self) -> None:  # noqa: N802 (stdlib API)
        self._reading_done()
        if self.path == "/health":
            self._json(200, {"ok": True})
            return
        if self.path == "/mcp" and self.mcp is not None:
            self._mcp_method_not_allowed()
            return
        if self.path not in ("/tools", "/metrics"):
            self._json(404, {"error": "not found"})
            return
        ok, principal = self._authenticate()
        if not ok:
            return
        if self.path == "/tools":
            self._json(200, [tool_schema()])
            return
        if self.metrics is None:
            self._json(404, {"error": "metrics not configured"})
            return
        if self.auth is not None and not self.auth.is_admin(principal):
            self._json(403, {"error": "metrics require an admin principal"})
            return
        body = self.metrics.render().encode("utf-8")
        self._count(200)
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_HEAD(self) -> None:  # noqa: N802
        self._reading_done()
        if self.path == "/health":
            self._json(200, {"ok": True})
        else:
            self._json(405, {"error": "HEAD is only served for /health"},
                       headers={"Allow": "GET, POST"})

    def do_DELETE(self) -> None:  # noqa: N802
        self._reading_done()
        if self.path == "/mcp" and self.mcp is not None:
            self._mcp_method_not_allowed()
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/mcp" and self.mcp is not None:
            self._mcp_post()
            return
        if self.path != "/recall":
            self._json(404, {"error": "not found"})
            return
        request = self._recall_request(body_principal_without_auth=False)
        if request is None:
            return
        principal = request.pop("principal")
        try:
            self._json(200, handle_recall(self.router, request, principal=principal))
        except UnauthorizedMode as e:
            self._refuse(403, str(e), principal)
        except Exception as e:  # last-resort safety net
            self._json(500, self._internal_error(e, principal))

    # ── shared request handling ──────────────────────────────────────────

    def _recall_request(self, body_principal_without_auth: bool) -> Optional[dict]:
        """Authenticate, read and validate a recall request. Returns keyword
        arguments for the router with `principal` settled, or None when a
        response has already been sent. `body_principal_without_auth` says
        whether this route, with no auth configured, takes the principal from
        the body."""
        ok, authenticated = self._authenticate()
        if not ok:
            return None
        if not self._charge(authenticated):
            self._discard_body()
            return None
        ok, body = self._read_json(authenticated)
        if not ok:
            return None
        try:
            request = parse_recall(body)
        except BadRequest as e:
            self._refuse(400, str(e), authenticated)
            return None
        if self.auth is not None:
            # The token says who this is. A body that names someone else is
            # refused rather than silently overridden, so a client cannot
            # believe it is acting as one tenant while acting as another.
            claimed = request["principal"]
            if claimed is not None and claimed != authenticated:
                self._refuse(403, "principal does not match the token", authenticated)
                return None
            request["principal"] = authenticated
        elif not body_principal_without_auth:
            request["principal"] = None
        return request

    def _authenticate(self) -> tuple[bool, Optional[str]]:
        """(True, principal) to proceed; (False, None) after sending a 401.
        With no auth configured, proceeds with no principal."""
        if self.auth is None:
            return True, None
        principal = None
        get_all = getattr(self.headers, "get_all", None)  # absent for HTTP/0.9
        if get_all is not None:
            headers = get_all("Authorization") or []
            if len(headers) == 1:
                principal = self.auth.authenticate(headers[0])
        if principal is None:
            self._refuse(401, "missing or invalid bearer token", None,
                         headers={"WWW-Authenticate": 'Bearer realm="cortex"'})
            self._discard_body()
            return False, None
        return True, principal

    def _content_length(self) -> int:
        """Declared body length; -1 if it is not a plain non-negative integer
        (no sign, no underscores, no padding) or is given more than once."""
        values = self.headers.get_all("Content-Length") or []
        if not values:
            return 0
        if len(values) != 1 or not re.fullmatch(r"[0-9]{1,15}", values[0].strip()):
            return -1
        return int(values[0])

    def _discard_body(self, up_to: int = _DRAIN_BYTES) -> None:
        """After answering a request whose body was never read: read and drop
        what the client is still sending, up to `up_to` bytes and for at most
        `_DRAIN_TIMEOUT_S` seconds in all, then close.

        Hanging up on a client in the middle of its upload gives it a broken
        pipe instead of the answer. The answer has already been sent, so a
        client that sends nothing is not kept waiting for it, and the time
        limit is a deadline, so one that trickles cannot hold the thread."""
        self.close_connection = True
        if self.command != "POST":
            return                          # only an upload is worth waiting for
        remaining = self._content_length()
        if not 0 < remaining <= up_to:
            return
        deadline = time.monotonic() + _DRAIN_TIMEOUT_S
        # Waiting for the rest of an upload is waiting on the client again: a
        # server with a connection cap may cut this connection to make room.
        self._reading_resumed()
        try:
            self.wfile.flush()
            while remaining > 0:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self.connection.settimeout(left)
                chunk = self.rfile.read1(min(remaining, 64 * 1024))
                if not chunk:
                    break
                remaining -= len(chunk)
        except OSError:
            pass
        finally:
            self._reading_done()

    def _read_body(self) -> bytes:
        """The request body, whichever way it is framed. Raises `BodyError`.
        Reading the request, which a server with a connection cap puts a
        deadline on, ends here, whether the body came or not."""
        try:
            return self._read_body_framed()
        finally:
            self._reading_done()

    def _read_body_framed(self) -> bytes:
        """The body as `_read_body` explains.

        A body is framed by `Content-Length` or by `Transfer-Encoding:
        chunked` (what a client that streams its body, not knowing its size
        in advance, sends). Both at once is how a request is smuggled past a
        proxy that reads one of them, so it is refused, as is any encoding
        but plain chunked."""
        self._acknowledge_expect()
        encodings = self.headers.get_all("Transfer-Encoding") or []
        if encodings:
            if (len(encodings) != 1 or encodings[0].strip().lower() != "chunked"
                    or self.headers.get("Content-Length") is not None):
                raise BodyError(400, "unsupported Transfer-Encoding, or both it and "
                                     "Content-Length")
            return self._read_chunked()
        length = self._content_length()
        if length < 0:
            raise BodyError(400, "bad Content-Length")
        if length > MAX_BODY_BYTES:
            raise BodyError(413, f"body is larger than {MAX_BODY_BYTES} bytes")
        body = self.rfile.read(length) if length else b""
        if len(body) != length:
            # The client went away (or was cut) part-way through its body. Not
            # a request to answer, and not one to run on what arrived: it might
            # happen to be valid JSON.
            raise ConnectionResetError("the client closed the connection before the end of "
                                       "its body")
        return body

    def _acknowledge_expect(self) -> None:
        """A client that sent `Expect: 100-continue` holds its body back until
        told to go on, and (curl does) goes on anyway after a second. Say it
        now. Only here, after the caller has been authenticated and the
        request accepted: a refused request is not invited to upload."""
        if (self.headers.get("Expect", "").strip().lower() == "100-continue"
                and getattr(self, "request_version", "HTTP/1.0") >= "HTTP/1.1"):
            try:
                self.wfile.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                self.wfile.flush()
            except OSError:
                pass

    def _read_chunked(self) -> bytes:
        body = bytearray()
        while True:
            size = self._chunk_line()
            if not re.fullmatch(rb"[0-9A-Fa-f]{1,8}", size.split(b";", 1)[0].strip()):
                raise BodyError(400, "bad chunk size")
            size_n = int(size.split(b";", 1)[0].strip(), 16)
            if size_n == 0:
                break
            if len(body) + size_n > MAX_BODY_BYTES:
                raise BodyError(413, f"body is larger than {MAX_BODY_BYTES} bytes")
            chunk = self.rfile.read(size_n)
            if len(chunk) != size_n or self.rfile.readline(3) not in (b"\r\n", b"\n"):
                raise BodyError(400, "truncated or malformed chunk")
            body += chunk
        for _ in range(32):                    # trailers, which are read and dropped
            if not self._chunk_line():
                return bytes(body)
        raise BodyError(400, "too many trailers")

    def _chunk_line(self) -> bytes:
        line = self.rfile.readline(_CHUNK_LINE_MAX + 1)
        if not line.endswith(b"\n") or len(line) > _CHUNK_LINE_MAX:
            raise BodyError(400, "bad chunk framing")
        return line.rstrip(b"\r\n")

    def _read_json(self, principal: Optional[str] = None) -> tuple[bool, object]:
        """(True, the request body as JSON), or (False, None) after sending an
        error. The body may be any JSON value, `null` included. `principal`
        is only for the log."""
        try:
            raw = self._read_body()
        except BodyError as e:
            if e.status == 413:
                self._refuse(413, e.message, principal)
                self._discard_body(_DRAIN_OVERSIZED_BYTES)
            else:
                self.close_connection = True
                self._refuse(e.status, e.message, principal)
            return False, None
        try:
            return True, json.loads(raw.decode("utf-8") or "{}")
        except (ValueError, RecursionError) as e:
            # ValueError covers malformed JSON, bad UTF-8, and numbers too
            # long for Python to convert.
            self._refuse(400, f"bad json: {type(e).__name__}", principal)
            return False, None

    def _refuse(self, code: int, message: str, principal: Optional[str],
                headers: dict[str, str] | None = None, *, log_it: bool = True) -> None:
        """Answer a request that is not going to be served, and log it."""
        if log_it:
            log.warning("%r %s -> %d %s (principal=%s, client=%s)", self.command,
                        self._route(), code, message, principal, self.client_address[0])
        self._json(code, {"error": message}, headers=headers)

    # ── limits ───────────────────────────────────────────────────────────

    def _reading_done(self) -> None:
        """Tell a server that caps its connections that this one has sent
        everything it was going to, so it is no longer waiting on the client
        (and cannot be cut to make room, or for being slow to send)."""
        done = getattr(self.server, "reading_done", None)
        if done is not None:
            done(self.request)

    def _reading_resumed(self) -> None:
        resumed = getattr(self.server, "reading_resumed", None)
        if resumed is not None:
            resumed(self.request)

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        finally:
            self._leave_inflight()

    def _leave_inflight(self) -> None:
        key, self._inflight_key = self._inflight_key, None
        if key is not None and self.inflight is not None:
            self.inflight.release(key)

    def _rate_limit_key(self, principal: Optional[str]) -> tuple:
        if principal is not None:
            return ("principal", principal)
        return ("address", client_key(self.client_address[0]))

    def _charge(self, principal: Optional[str], cost: int = 1,
                answer: "Callable[[float], None] | None" = None) -> bool:
        """Take `cost` recalls from this caller's allowance and a place among
        the requests it may have running. False after answering 429 (by
        `answer(wait_s)` if given, else the JSON way): the caller is to wait
        `Retry-After` seconds. True when there is no limit, and the place is
        given back when the request has been dealt with."""
        limiter, inflight = self.limiter, self.inflight
        if limiter is None and inflight is None:
            return True
        key = self._rate_limit_key(principal)
        if limiter is not None:
            ok, wait = limiter.allow(key, cost)
            if not ok:
                self._refused_by_limit(principal, key, wait, "rate", answer)
                return False
        if inflight is not None and self._inflight_key is None:
            if not inflight.acquire(key):
                self._refused_by_limit(principal, key, 1.0, "concurrency", answer)
                return False
            self._inflight_key = key
        return True

    def _refused_by_limit(self, principal: Optional[str], key: tuple, wait: float, why: str,
                          answer: "Callable[[float], None] | None") -> None:
        record = getattr(self.metrics, "record_rate_limited" if why == "rate"
                         else "record_concurrency_limited", None)
        if record is not None:
            try:
                record(principal)
            except Exception:
                pass
        skipped = self.limit_log.take((why, key)) if self.limit_log is not None else 0
        if skipped is not None:
            log.warning("%r %s -> 429 %s (principal=%s, client=%s)%s",
                        self.command, self._route(),
                        "rate limit exceeded" if why == "rate"
                        else "too many requests running at once",
                        principal, self.client_address[0],
                        f"; {skipped} more refused since the last line" if skipped else "")
        if answer is not None:
            answer(wait)
        else:
            self._refuse(429, "rate limit exceeded" if why == "rate"
                         else "too many requests running at once", principal,
                         headers={"Retry-After": retry_after_header(wait)}, log_it=False)

    def _internal_error(self, e: Exception, principal: Optional[str] = None) -> dict:
        # Name the kind of failure to the client, not its details: exception
        # text can carry paths, queries or another tenant's configuration.
        # The details go to the log.
        log.error("%r %s failed (principal=%s)", self.command, self._route(), principal,
                  exc_info=e)
        return {"error": "internal error", "type": type(e).__name__}

    def _route(self) -> str:
        """The path if it is one we serve, else "other": a label that an
        outsider cannot use to create unbounded metric series."""
        path = getattr(self, "path", "") or ""
        return path if path in _ROUTES else "other"

    def _count(self, code: int) -> None:
        record = getattr(self.metrics, "record_http", None)
        if record is not None:
            try:
                record(self._route(), code)
            except Exception:
                pass

    def send_error(self, code, message=None, explain=None) -> None:
        """The stdlib's own refusals (malformed request line, unsupported
        method, oversized headers) in the same shape as ours: JSON, counted
        and logged."""
        try:
            phrase = HTTPStatus(code).phrase
        except ValueError:
            phrase = "error"
        self.close_connection = True
        # The stdlib puts the offending request line, method or version into
        # its message ("Bad request syntax ('GET /x?token=... HTTP/1.1')"). It
        # is client-supplied, can hold a credential the client sent in the
        # wrong place, and reaches the client and the log. Keep the kind of
        # error, not the text.
        text = re.sub(r"\s*\(.*\)\s*$", "", message or phrase, flags=re.S) or phrase
        log.warning("%r %s -> %d %s (client=%s)", getattr(self, "command", None),
                    self._route(), code, text, self.client_address[0])
        self._json(code, {"error": text}, headers={"Connection": "close"})

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        # Suppress default access log; rely on telemetry instead.
        return

    def _json(self, code: int, body, headers: dict[str, str] | None = None) -> None:
        data = json.dumps(body, default=str).encode("utf-8")
        self._count(code)
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":          # a response to HEAD has no body
            self.wfile.write(data)


_REFUSED_BODY = json.dumps({"error": "too many connections, retry shortly"}).encode()
_REFUSED = (b"HTTP/1.0 503 Service Unavailable\r\nContent-Type: application/json\r\n"
            b"Retry-After: 1\r\nConnection: close\r\nContent-Length: "
            + str(len(_REFUSED_BODY)).encode() + b"\r\n\r\n" + _REFUSED_BODY)


class _Conn:
    """A connection a capped server holds: where it came from, when, and
    whether the server is still waiting for the client to finish sending its
    request."""
    __slots__ = ("t0", "reading", "addr")

    def __init__(self, t0: float, addr: str) -> None:
        self.t0 = t0
        self.reading = True
        self.addr = addr


class CortexServer(ThreadingHTTPServer):
    """One thread per connection, so a slow or silent client holds up only
    itself (the handler's socket timeout ends it).

    With `max_connections` (a `ServerLimits` field; 0, the default for the
    library, means no cap) the server holds at most that many connections.
    A connection counts from accept until its socket is disposed of, which is
    the one place every path ends, so a slot cannot leak whatever goes wrong
    (a thread that will not start, a handler that raises). It is released
    before the socket is closed, so a client that reconnects at once is not
    refused for a slot that was already free.

    When the server is full, a new connection takes the place of one still
    *sending its request* (for at least `EVICT_MIN_AGE_S`), because that is what
    a slow or silent attacker holds open and a client being served is not: the
    oldest one of the address holding the most connections, so a source that
    takes many slots is the one that loses one, and a client with a single slow
    upload is spared while there is one. Only when there is none is the
    newcomer refused (503, with `Retry-After`). A connection that takes longer than `READ_DEADLINE_S` to
    send a whole request (the socket timeout is per read, so a client sending
    a byte at a time would never trip it) is cut. A connection being served is
    never cut, so a flood of valid callers is for the rate limiter to
    answer."""
    daemon_threads = True
    # The stdlib default of 5 pending connections resets clients under even
    # modest bursts.
    request_queue_size = 128
    READ_DEADLINE_S = 20.0
    EVICT_MIN_AGE_S = 0.25
    # When accepting fails for want of file descriptors, memory or buffers
    # the stdlib loop tries again at once and spins a core; wait instead.
    ACCEPT_BACKOFF_S = 0.1
    _ACCEPT_ERRNOS = frozenset({errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM})

    def __init__(self, server_address, handler_class, *args, max_connections: int = 0,
                 metrics: "PrometheusTelemetry | None" = None, **kwargs):
        # An IPv6 literal ("::1") needs an IPv6 socket; the stdlib server is
        # IPv4 unless told otherwise.
        if ":" in str(server_address[0]):
            self.address_family = socket.AF_INET6
        self.max_connections = int(max_connections)
        self.metrics = metrics
        self._conns: dict[socket.socket, _Conn] = {}
        self._held_by: dict[str, int] = {}              # address -> connections held
        self._conn_lock = threading.Lock()
        self._conn_log = LogThrottle(5.0)
        self.peak_connections = 0
        self.refused = self.evicted = self.cut_for_slowness = self.accept_errors = 0
        super().__init__(server_address, handler_class, *args, **kwargs)
        add_gauge = getattr(metrics, "add_gauge", None)
        if self.max_connections and add_gauge is not None:
            add_gauge("connections_open", lambda: self.open_connections)

    @property
    def open_connections(self) -> int:
        return len(self._conns)

    # ── the cap ──────────────────────────────────────────────────────────

    def process_request(self, request, client_address) -> None:
        if self.max_connections:
            now = time.monotonic()
            addr = str(client_address[0])
            victim = None
            full = False
            with self._conn_lock:
                if len(self._conns) >= self.max_connections:
                    victim = self._pick_victim(now)
                    if victim is None:
                        full = True
                    else:
                        # Hung up while it is still on the books and the lock is
                        # held: its own thread takes the same lock to forget it
                        # before the socket is closed, so the hang-up cannot reach
                        # a descriptor that was closed and reused, and a handler
                        # that has just finished reading cannot be cut after the
                        # decision to cut it was made.
                        _hang_up(victim)
                        self._forget(victim)
                        self.evicted += 1
                if not full:
                    self._conns[request] = _Conn(now, addr)
                    self._held_by[addr] = self._held_by.get(addr, 0) + 1
                    self.peak_connections = max(self.peak_connections, len(self._conns))
            if victim is not None:
                self._count_connection("evicted", client_address, "cut to make room")
            if full:
                self._refuse_connection(request, client_address)
                return
        super().process_request(request, client_address)

    def _pick_victim(self, now: float):
        """The connection to cut to make room (the lock is held): of those
        still sending their request for at least `EVICT_MIN_AGE_S`, the oldest
        from the address that holds the most connections."""
        best, best_key = None, None
        for sock, conn in self._conns.items():          # in the order they came
            if not conn.reading or now - conn.t0 < self.EVICT_MIN_AGE_S:
                continue
            key = self._held_by.get(conn.addr, 0)
            if best_key is None or key > best_key:      # a tie keeps the older one
                best, best_key = sock, key
        return best

    def _forget(self, sock) -> None:
        """Drop a connection from the books (the lock is held). Safe to repeat."""
        conn = self._conns.pop(sock, None)
        if conn is not None:
            left = self._held_by.get(conn.addr, 1) - 1
            if left > 0:
                self._held_by[conn.addr] = left
            else:
                self._held_by.pop(conn.addr, None)

    def shutdown_request(self, request) -> None:
        with self._conn_lock:
            self._forget(request)                   # the slot is free before the socket is
        super().shutdown_request(request)

    def reading_done(self, request) -> None:
        """The handler has the whole request (or needs no more of it)."""
        with self._conn_lock:
            conn = self._conns.get(request)
            if conn is not None:
                conn.reading = False

    def reading_resumed(self, request) -> None:
        """The handler is waiting on the client again (draining an upload it
        refused): evictable, and measured from now."""
        with self._conn_lock:
            conn = self._conns.get(request)
            if conn is not None:
                conn.reading, conn.t0 = True, time.monotonic()

    def service_actions(self) -> None:
        """Called by `serve_forever` every poll: cut connections that have
        been sending their request for too long."""
        super().service_actions()
        if not self.max_connections:
            return
        now = time.monotonic()
        cut = 0
        with self._conn_lock:
            for sock, conn in self._conns.items():
                if conn.reading and now - conn.t0 > self.READ_DEADLINE_S:
                    conn.reading = False                 # once
                    _hang_up(sock)                       # under the lock: see process_request
                    cut += 1
        for _ in range(cut):
            self._count_connection("deadline", None, "took too long to send its request")

    def _refuse_connection(self, request, client_address) -> None:
        self._count_connection("refused", client_address, "no free connection slot")
        try:
            request.setblocking(False)
            request.send(_REFUSED)          # a fresh socket's buffer takes it
            request.recv(65536)             # what it had sent, so closing does not reset it
        except OSError:
            pass
        self.shutdown_request(request)

    def _count_connection(self, event: str, client_address, why: str) -> None:
        if event == "refused":
            self.refused += 1
        elif event == "deadline":
            self.cut_for_slowness += 1
        record = getattr(self.metrics, "record_connection", None)
        if record is not None:
            try:
                record(event)
            except Exception:
                pass
        skipped = self._conn_log.take(event)
        if skipped is not None:
            held = (f" ({len(self._conns)} open of {self.max_connections})"
                    if self.max_connections else "")
            log.warning("connection %s: %s%s%s", event, why, held,
                        f"; {skipped} more since the last line" if skipped else "")

    # ── the accept loop ──────────────────────────────────────────────────

    def get_request(self):
        try:
            return super().get_request()
        except OSError as e:
            if e.errno in self._ACCEPT_ERRNOS:
                self.accept_errors += 1
                self._count_connection("accept_error", None,
                                       f"accept failed ({errno.errorcode.get(e.errno, e.errno)})")
                time.sleep(self.ACCEPT_BACKOFF_S)
            raise                              # the stdlib loop swallows an OSError

    def handle_error(self, request, client_address) -> None:
        # A client that hangs up or times out is not an error worth a
        # traceback on stderr; anything else is logged with one.
        import sys
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            log.debug("connection from %s ended: %r", client_address[0], exc)
        else:
            log.error("unhandled error serving %s", client_address[0], exc_info=exc)


def _hang_up(sock) -> None:
    """End a connection from outside its thread, which wakes the read that
    thread is blocked in."""
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def _tenant_token_problems(router: Router, auth: TokenAuth, *,
                           say_strict: bool = False) -> list[str]:
    """Tenants and tokens that do not line up. Checked when the server starts
    and again each time a watched tokens file is applied. A strict router
    refuses a principal with no tenant entry on purpose, so at start that is
    not reported; after a reload it is, because the operator did not see
    the new principal arrive (`say_strict`)."""
    tenants = getattr(router, "_tenants", None)
    if not isinstance(tenants, dict):
        return []
    problems: list[str] = []
    issued = set(auth.principals())
    without_tenant = sorted(issued - set(tenants) - auth.admins)
    without_token = sorted(set(tenants) - issued)
    if without_tenant:
        if getattr(router, "_strict_tenants", False):
            if say_strict:
                problems.append(
                    f"principals with a token but no tenant entry: {without_tenant}. The "
                    "router is strict, so every request from them fails (500) until they "
                    "have one.")
        else:
            problems.append(
                f"principals with a token but no tenant entry: {without_tenant}. They "
                "run under the router's own policy and gate (check for a typo, or "
                "use Router(strict_tenants=True) to refuse them).")
    if without_token:
        problems.append(
            f"tenant entries that no token maps to: {without_token}. They can "
            "never be selected (check for a typo).")
    return problems


def follow_tokens(auth: TokenAuth, interval_s: float, *, router: Router | None = None,
                  metrics: PrometheusTelemetry | None = None,
                  max_stale_s: float | None = None) -> None:
    """Have a `TokenAuth` made by `TokenAuth.from_file` follow its file every
    `interval_s` seconds (`auth.watch`), and let the server's owner see it
    happen: each applied file is checked against the router's tenants and
    counted (`cortex_tokens_reload_total{result}`), a file that was refused is
    counted too, and `cortex_tokens_file_stale` is 1 while the file on disk is
    one that was refused. Stop with `auth.close()`."""
    record = getattr(metrics, "record_tokens_reload", None)

    def on_event(event: dict) -> None:
        kind = event["event"]
        if record is not None and kind in ("reloaded", "failed", "closed"):
            record({"reloaded": "ok", "failed": "error", "closed": "closed"}[kind])
        if kind == "reloaded" and router is not None:
            for problem in _tenant_token_problems(router, auth, say_strict=True):
                log.warning("after reloading the tokens: %s", problem)

    if max_stale_s is not None:
        if isinstance(max_stale_s, bool) or not isinstance(max_stale_s, (int, float)) \
                or not max_stale_s >= interval_s:
            raise ValueError("max_stale_s must be a number of seconds, at least the interval")
        auth.max_stale_s = float(max_stale_s)
    auth.watch(interval_s, on_event)
    add_gauge = getattr(metrics, "add_gauge", None)
    if add_gauge is not None:
        add_gauge("tokens_file_stale", lambda: 1.0 if auth.stale else 0.0)
        add_gauge("tokens_fail_closed", lambda: 1.0 if auth.failed_closed else 0.0)


def _startup_checks(router: Router, auth: TokenAuth | None, body_principal: bool) -> None:
    """Warn about configurations that look fine and are not."""
    problems: list[str] = []
    tenants = getattr(router, "_tenants", None)
    if auth is None:
        if tenants is not None and not body_principal:
            problems.append(
                "the router has per-tenant configuration but the server has no auth: "
                "/recall runs with no principal, so no tenant's configuration applies. "
                "Pass auth=TokenAuth(...).")
        if tenants is not None and body_principal:
            problems.append(
                "the router has per-tenant configuration but the server has no auth: "
                "the principal is taken from the request body, so any caller can "
                "select any tenant's configuration. Pass auth=TokenAuth(...).")
        if body_principal and getattr(router, "authorizer", allow_all) is not allow_all:
            problems.append(
                "the router has an authorizer but the server has no auth: the "
                "principal it decides on is taken from the request body, so any "
                "caller can claim an allowed one. Pass auth=TokenAuth(...).")
    else:
        problems.extend(_tenant_token_problems(router, auth))
    for problem in problems:
        log.warning(problem)
        warnings.warn(problem, RuntimeWarning, stacklevel=4)


def _bound_handler(router: Router,
                   metrics: PrometheusTelemetry | None = None,
                   auth: TokenAuth | None = None,
                   base: type[CortexHandler] = CortexHandler,
                   mcp: McpServer | None = None,
                   allowed_origins: Iterable[str] = (),
                   allowed_hosts: Iterable[str] = (),
                   limits: ServerLimits | None = None) -> type[CortexHandler]:
    # Inject the router (and optional metrics / auth / MCP) via a subclass —
    # BaseHTTPRequestHandler is instantiated per-request by the server, so we
    # can't pass state through __init__.
    _startup_checks(router, auth, base.serves_body_principal_route)
    origins = frozenset(o.strip().lower() for o in allowed_origins)
    hosts = frozenset(h.strip().lower() for h in allowed_hosts)
    limiter = (limits.limiter(len(auth.principals()) if auth is not None else 0)
               if limits is not None else None)
    add_gauge = getattr(metrics, "add_gauge", None)
    if limiter is not None and add_gauge is not None:
        add_gauge("rate_limit_callers", lambda: len(limiter))
        # A running total: callers whose allowance was forgotten before it had
        # refilled, because more were active than the table holds. Above zero
        # the limit is being bypassed for them; raise the table or use tokens.
        add_gauge("rate_limit_active_evictions", lambda: limiter.evicted_active)
    return type("Bound" + base.__name__, (base,),
                {"router": router, "metrics": metrics, "auth": auth, "mcp": mcp,
                 "mcp_allowed_origins": origins, "mcp_allowed_hosts": hosts,
                 "mcp_slots": threading.BoundedSemaphore(mcp_http.MAX_CONCURRENT),
                 "limiter": limiter, "limit_log": LogThrottle(10.0),
                 "inflight": limits.inflight() if limits is not None else None})


def _server_kwargs(limits: ServerLimits | None,
                   metrics: PrometheusTelemetry | None) -> dict:
    """What a `CortexServer` is told about its connection cap: nothing when
    there is none, so a server without limits is built as it always was."""
    if limits is None:
        return {}
    return {"max_connections": limits.max_connections, "metrics": metrics}


def serve(router: Router, host: str = "127.0.0.1", port: int = 8765,
          metrics: PrometheusTelemetry | None = None,
          auth: TokenAuth | None = None,
          mcp: McpServer | None = None,
          allowed_origins: Iterable[str] = (),
          allowed_hosts: Iterable[str] = (),
          limits: ServerLimits | None = None) -> None:
    """Block, serving the router. Ctrl-C / KeyboardInterrupt to stop. Pass
    `mcp=McpServer(router)` to also serve `POST /mcp`, and `limits` to rate
    limit recalls and cap connections (`cortex.limits.ServerLimits`)."""
    httpd = CortexServer((host, port),
                         _bound_handler(router, metrics, auth, mcp=mcp,
                                        allowed_origins=allowed_origins,
                                        allowed_hosts=allowed_hosts, limits=limits),
                         **_server_kwargs(limits, metrics))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def serve_background(router: Router, host: str = "127.0.0.1",
                     port: int = 0,
                     metrics: PrometheusTelemetry | None = None,
                     auth: TokenAuth | None = None,
                     mcp: McpServer | None = None,
                     allowed_origins: Iterable[str] = (),
                     allowed_hosts: Iterable[str] = (),
                     limits: ServerLimits | None = None,
                     ) -> tuple[HTTPServer, int]:
    """Start the server in a daemon thread; returns (httpd, bound_port). Use
    port=0 to bind an ephemeral port (recommended in tests)."""
    httpd = CortexServer((host, port),
                         _bound_handler(router, metrics, auth, mcp=mcp,
                                        allowed_origins=allowed_origins,
                                        allowed_hosts=allowed_hosts, limits=limits),
                         **_server_kwargs(limits, metrics))
    Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, httpd.server_address[1]
