"""A small MCP client: enough for one cortex brain to call one tool on another
MCP server (GBrain's `gbrain serve`, another cortex, anything that speaks MCP).

Standard library only. It speaks the same protocol revisions the cortex MCP
server does: the `initialize` handshake of 2024-11-05 to 2025-11-25, and the
stateless 2026-07-28 revision (`server/discover`, a per-request envelope).

What it is not: a general client. It calls tools and lists them; it does not
use resources, prompts, subscriptions, sampling, roots or elicitation, and it
tells the server so (it declares no capabilities and answers any request the
server sends it with "method not found", except `ping`). A server that needs
those to answer a query cannot be used.

Two transports:

- stdio: the command is started as a subprocess (no shell; arguments are
  passed as given; an environment of its own, see `child_environment`) and
  spoken to line by line. One reader thread demultiplexes the answers, so any
  number of calls can be in flight on one process.
- HTTP: one POST per message. A reply may be JSON or an event stream; either
  is read, to its end or to the reply that was asked for, within the size and
  time limits. Redirects are never followed (an allow-listed host must not be
  able to send the client, and its credentials, somewhere else), TLS is always
  verified, and a bearer token is only ever sent over TLS or to a loopback
  host.

Every failure of the client's own operations reaches a caller as an
`McpClientError`, whose text is bounded and made of this module's words. What a
remote server said (an error message, the tail of its stderr) goes to the log,
bounded and with control characters removed, and not into text a model may
read; the one exception is an error about a tool's schema, which may quote a
few of the remote's tool and argument names, cleaned and cut.

Time limits are hard. A call returns within the time it was given whatever the
server does: no message waits on a pipe or a socket without a deadline (stdio
writes go through a queue to a thread that gives up on a server that reads
nothing; HTTP has a watchdog that shuts the socket), and `close()` is bounded
too. See `docs/INTEGRATIONS.md`, "The other direction".
"""
from __future__ import annotations

import base64
import collections
import http.client
import ipaddress
import itertools
import json
import logging
import math
import os
import queue
import re
import select
import signal
import socket
import ssl
import subprocess
import threading
import time
import unicodedata
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit

log = logging.getLogger("cortex.mcp.client")

HANDSHAKE_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
MODERN_VERSION = "2026-07-28"
MODES = ("handshake", "stateless", "auto")

DEFAULT_MAX_MESSAGE_BYTES = 2 << 20            # one message from the server
MAX_MAX_MESSAGE_BYTES = 64 << 20
MAX_OUTGOING_BYTES = 256 << 10                 # one message to the server
MAX_PENDING = 64                               # calls in flight on one stdio process
MAX_TOOL_PAGES = 20
MAX_TOOLS = 1000                               # tools kept from a listing
MAX_SERVER_REQUESTS = 8                        # refused in one HTTP exchange, then ignored
WRITE_STALL_S = 15.0                           # a server that reads nothing for this long is dead
TOOLS_TTL_FLOOR_S = 60.0                       # see McpClient.tools
MAX_START_WAITERS = 4                          # calls parked on a server that is still starting
MAX_ERROR_CHARS = 200

_META = "io.modelcontextprotocol/"
PROTOCOL_VERSION_KEY = _META + "protocolVersion"
CLIENT_CAPABILITIES_KEY = _META + "clientCapabilities"
CLIENT_INFO_KEY = _META + "clientInfo"

# What a started server gets from cortex's own environment, and nothing else:
# enough for a program to find its interpreter and write a temporary file. A
# server that needs more (HOME, an API key) is given it by name in the config.
SAFE_ENVIRONMENT = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TEMP", "TMP",
                    "SYSTEMROOT", "COMSPEC", "PATHEXT")

# Characters that are never shown from outside text: controls, format
# characters (zero-width, bidi, tag characters), surrogates, private use,
# unassigned, and line/paragraph separators.
_STRIPPED = frozenset(("Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"))
_EOL = re.compile(rb"\r\n|\n|\r")
_SESSION_ID = re.compile(r"[\x21-\x7e]{1,4096}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


# ── errors ───────────────────────────────────────────────────────────────


class McpClientError(Exception):
    """Something went wrong talking to the server. `str(e)` is safe to show."""


class McpConnectionError(McpClientError):
    """The server could not be reached, went away, or sent something that is
    not a usable connection (too large, not JSON)."""


class McpTimeout(McpClientError):
    """The server did not answer in time."""


class McpStarting(McpClientError):
    """A connection is still being made by another call. Not a fault of the
    server: callers must not count it against it."""


class McpBusyError(McpClientError):
    """Too many calls are already waiting on this connection, or the server
    said it is busy (HTTP 429/503)."""


class McpAuthError(McpClientError):
    """The server refused the credentials (HTTP 401 or 403)."""


class McpProtocolError(McpClientError):
    """The server answered, but not in a way this client understands."""


class McpRemoteError(McpClientError):
    """The server answered a request with a JSON-RPC error. `code` is its
    number; the text it sent is in `remote_message` for the log only."""

    def __init__(self, code: int, remote_message: str, data: object = None):
        super().__init__(f"the server answered with error {code}")
        self.code = code
        self.remote_message = remote_message
        self.data = data                 # as the server sent it: read, never shown


class _SessionExpired(McpClientError):
    """The HTTP server no longer knows this session (404 for a session id)."""


def clean(text: object, limit: int = MAX_ERROR_CHARS) -> str:
    """Text from outside, fit for a log line or a terminal: controls, format
    characters (zero-width, bidirectional, tag characters), surrogates and
    separators become spaces, and it is bounded."""
    raw = str(text)[:limit * 4 + 8]
    out = "".join(" " if c.isspace() or unicodedata.category(c) in _STRIPPED else c
                  for c in raw).strip()
    return out if len(out) <= limit else out[:limit] + "..."


# ── the environment a started server gets ────────────────────────────────


def child_environment(env: Mapping[str, str] | None = None,
                      env_pass: Sequence[str] = (),
                      source: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment of a server cortex starts: the few variables of
    SAFE_ENVIRONMENT, then each name in `env_pass` copied from `source`
    (default: this process's environment; a name that is not set there is not
    passed), then `env`'s values, which win. cortex's own environment holds
    tokens and settings of its own that a third party's program has no use
    for, so nothing else is inherited."""
    source = os.environ if source is None else source
    out = {k: source[k] for k in SAFE_ENVIRONMENT if k in source}
    for name in env_pass:
        if name in source:
            out[name] = source[name]
    out.update(env or {})
    return out


def valid_env_name(name: object) -> bool:
    return isinstance(name, str) and _ENV_NAME.fullmatch(name) is not None


# ── stdio ────────────────────────────────────────────────────────────────


class _Waiter:
    __slots__ = ("event", "message")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.message: dict | None = None


class StdioConnection:
    """One started server process and the conversation with it.

    Thread-safe. `request` returns the server's answer message (a dict with
    `result` or `error`); the caller reads it. After the process ends, or
    sends something that cannot be a message (a line longer than the limit),
    or stops reading its input for WRITE_STALL_S seconds, `broken` is True and
    every request fails at once: make a new connection.

    No caller and no reader thread ever waits on the pipe to the server: every
    message goes through a queue to a writer thread, which writes without
    blocking and gives up on a server that reads nothing. A call's time limit
    is therefore always the limit it was given."""

    def __init__(self, argv: Sequence[str], env: Mapping[str, str], *,
                 cwd: str | None = None,
                 max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES):
        self.argv = list(argv)
        self.max_message_bytes = max_message_bytes
        self._lock = threading.Lock()
        self._pending: dict[int, _Waiter] = {}
        self._ids = itertools.count(1)
        self._broken: str | None = None
        self._closed = False
        self._stopping = False
        self.list_changed = threading.Event()     # the server said its tool list changed
        self.stderr_tail: collections.deque[str] = collections.deque(maxlen=20)
        self._outbox: queue.Queue = queue.Queue(maxsize=MAX_PENDING * 2 + 16)
        try:
            self._proc = subprocess.Popen(
                self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, env=dict(env), cwd=cwd, shell=False,
                close_fds=True,
                # Its own session: a Ctrl-C meant for cortex does not reach it,
                # and `close` can end the whole group (a launcher script's
                # children included).
                start_new_session=(os.name == "posix"))
        except OSError as e:
            raise McpConnectionError(
                f"could not start {clean(self.argv[0], 80)!r}: {type(e).__name__}") from None
        self._stdin_fd = self._proc.stdin.fileno()
        if os.name == "posix":
            os.set_blocking(self._stdin_fd, False)
        self._reader = threading.Thread(target=self._read_loop, name="cortex-mcp-client-read",
                                        daemon=True)
        self._errors = threading.Thread(target=self._drain_stderr, name="cortex-mcp-client-err",
                                        daemon=True)
        self._writer = threading.Thread(target=self._write_loop, name="cortex-mcp-client-write",
                                        daemon=True)
        for t in (self._reader, self._errors, self._writer):
            t.start()

    @property
    def broken(self) -> bool:
        return self._broken is not None or self._closed

    # ── reading ──────────────────────────────────────────────────────────

    def _read_loop(self) -> None:
        """Read lines from the server's output. On POSIX this polls (`select`)
        instead of blocking, so `close()` can stop it, and then close the pipe,
        even when something the server started still holds the other end."""
        reason = "the server closed the connection"
        try:
            if os.name != "posix":                                   # pragma: no cover
                self._read_blocking()
                return
            fd = self._proc.stdout.fileno()
            buf = bytearray()
            while not self._stopping:
                if not select.select([fd], [], [], 0.2)[0]:
                    continue
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                buf += chunk
                while True:
                    end = buf.find(b"\n")
                    if end < 0:
                        if len(buf) > self.max_message_bytes:
                            reason = "the server sent a message larger than the limit"
                            return
                        break
                    line = bytes(buf[:end])
                    del buf[:end + 1]
                    if len(line) > self.max_message_bytes:
                        reason = "the server sent a message larger than the limit"
                        return
                    self._handle_line(line)
        except (OSError, ValueError):
            pass
        finally:
            self._fail(reason)

    def _read_blocking(self) -> None:                                # pragma: no cover
        for line in iter(lambda: self._proc.stdout.readline(self.max_message_bytes + 1), b""):
            if len(line) > self.max_message_bytes and not line.endswith(b"\n"):
                return
            self._handle_line(line)

    def _handle_line(self, line: bytes) -> None:
        line = line.strip()
        if not line:
            return
        try:
            message = json.loads(line.decode("utf-8"))
        except (ValueError, RecursionError):
            log.debug("MCP server sent a line that is not JSON: %s", clean(line[:80]))
            return                              # a server may print to stdout; skip it
        try:
            self._dispatch(message)
        except Exception:                                           # noqa: BLE001
            # One strange message must not end the conversation, and the
            # reader must not die with calls waiting on it.
            log.debug("MCP server sent a message that could not be handled", exc_info=True)

    def _dispatch(self, message: object) -> None:
        if isinstance(message, list):                 # a batch (revision 2025-03-26 allows them)
            for item in message[:MAX_PENDING]:
                self._dispatch(item)
            return
        if not isinstance(message, dict):
            return
        if "method" in message:
            # A request or notification from the server. cortex declared no
            # capabilities, so a request is refused (and `ping` answered);
            # notifications (progress, logging) are not used. A list change is
            # remembered, so the tool check is made again.
            if "id" in message and _valid_id(message["id"]):
                if message.get("method") == "ping":
                    self._reply({"jsonrpc": "2.0", "id": message["id"], "result": {}})
                else:
                    self._reply({"jsonrpc": "2.0", "id": message["id"],
                                 "error": {"code": -32601, "message": "Method not found"}})
            elif message.get("method") == "notifications/tools/list_changed":
                self.list_changed.set()
            return
        rid = message.get("id")
        if not _valid_id(rid):
            return
        with self._lock:
            waiter = self._pending.pop(rid, None)
        if waiter is not None:                  # an answer to a call given up on: dropped
            waiter.message = message
            waiter.event.set()

    def _drain_stderr(self) -> None:
        """Keep the last lines the server wrote to stderr (for the log) and
        never let its stderr pipe fill, which would stall it."""
        try:
            fd = self._proc.stderr.fileno()
            pending = b""
            while not self._stopping:
                if os.name == "posix" and not select.select([fd], [], [], 0.2)[0]:
                    continue
                chunk = os.read(fd, 8192)
                if not chunk:
                    break
                pending = (pending + chunk)[-8192:]
                *lines, pending = pending.split(b"\n")
                for raw in lines:
                    text = clean(raw.decode("utf-8", "replace"), 300)
                    if text:
                        self.stderr_tail.append(text)
                        log.debug("MCP server stderr: %s", text)
        except (OSError, ValueError):
            pass

    def _fail(self, reason: str) -> None:
        with self._lock:
            if self._broken is None:
                self._broken = reason
            waiters, self._pending = list(self._pending.values()), {}
        for waiter in waiters:
            waiter.event.set()                  # message stays None: the caller reports `broken`
        if not self._closed:
            self._kill()
            self._stop_writer()

    # ── writing ──────────────────────────────────────────────────────────

    def _encode(self, message: dict) -> bytes:
        data = json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n"
        if len(data) > MAX_OUTGOING_BYTES:
            raise McpClientError("the request is too large to send")
        return data

    def _send(self, message: dict) -> None:
        """Queue a message for the server. Never blocks."""
        data = self._encode(message)
        if self.broken:
            raise McpConnectionError(self._broken or "the connection is closed")
        try:
            self._outbox.put_nowait(data)
        except queue.Full:
            raise McpBusyError("too many messages are waiting to be sent to this server") from None

    def _reply(self, message: dict) -> None:
        """Queue an answer to a request of the server's; dropped if it cannot
        be queued (a server that floods requests does not get unlimited
        answers, and the reader never waits)."""
        try:
            self._send(message)
        except McpClientError:
            pass

    def _write_loop(self) -> None:
        while True:
            data = self._outbox.get()
            if data is None or self._stopping:
                return
            try:
                self._write_all(data)
            except OSError:
                self._fail("the server stopped reading")
                return

    def _write_all(self, data: bytes) -> None:
        """Write `data` to the server's input without ever blocking for long:
        raises OSError if the server has not taken it within WRITE_STALL_S."""
        if os.name != "posix":                                      # pragma: no cover
            self._proc.stdin.write(data)
            self._proc.stdin.flush()
            return
        view = memoryview(data)
        stalled_since = time.monotonic()
        while view:
            if self._stopping:
                raise OSError("closing")
            try:
                n = os.write(self._stdin_fd, view)
            except BlockingIOError:
                if time.monotonic() - stalled_since > WRITE_STALL_S:
                    raise OSError("the server is not reading") from None
                select.select([], [self._stdin_fd], [], 0.2)
                continue
            view = view[n:]
            stalled_since = time.monotonic()

    def _stop_writer(self) -> None:
        self._stopping = True
        try:
            self._outbox.put_nowait(None)
        except queue.Full:
            pass

    def notify(self, method: str, params: dict | None = None, *,
               headers: Mapping[str, str] | None = None) -> None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)

    def request(self, method: str, params: dict, timeout: float, *,
                headers: Mapping[str, str] | None = None) -> dict:
        waiter = _Waiter()
        with self._lock:
            if self.broken:
                raise McpConnectionError(self._broken or "the connection is closed")
            if len(self._pending) >= MAX_PENDING:
                raise McpBusyError("too many calls are waiting on this server")
            rid = next(self._ids)
            self._pending[rid] = waiter
        try:
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            if not waiter.event.wait(max(timeout, 0.0)):
                if method != "initialize":          # which the protocol says is never cancelled
                    try:
                        self.notify("notifications/cancelled",
                                    {"requestId": rid, "reason": "timed out"})
                    except McpClientError:
                        pass
                raise McpTimeout(f"the server did not answer {method} in time")
            if waiter.message is None:
                raise McpConnectionError(self._broken or "the connection is closed")
            return waiter.message
        finally:
            with self._lock:
                self._pending.pop(rid, None)

    # ── ending ───────────────────────────────────────────────────────────

    def _kill(self) -> None:
        proc = self._proc
        if proc.poll() is None:
            _signal_group(proc, signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)

    def close(self) -> None:
        """End the server: close its input (a polite one stops), then
        terminate, then kill (its process group, so what it started in that
        group goes too). Idempotent, and bounded (a few seconds): nothing here
        waits on the server except through a timeout."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._broken is None:
                self._broken = "the connection is closed"
            waiters, self._pending = list(self._pending.values()), {}
        for waiter in waiters:
            waiter.event.set()
        self._stop_writer()
        proc = self._proc
        self._writer.join(timeout=1.0)
        if not self._writer.is_alive():           # closing the fd under a writer would be unsafe
            try:
                proc.stdin.close()
            except (OSError, ValueError):
                pass
        # A polite server stops when its input ends. Whether or not it did,
        # whatever is left of its group (a launcher's children, a server that
        # ignored the hint) is ended: terminated, then killed.
        kill = signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM
        for sig, wait in ((None, 1.0), (signal.SIGTERM, 1.0), (kill, 1.0)):
            if sig is not None:
                _signal_group(proc, sig)
            try:
                proc.wait(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                continue
        _signal_group(proc, kill)             # the leader is gone; its group may not be
        for t in (self._reader, self._errors, self._writer):
            t.join(timeout=0.5)
        # Closing a pipe a reader thread is blocked on would wait for it, so
        # only the ones whose reader has finished are closed here; the others
        # are closed by the garbage collector once whatever still holds the
        # other end of the pipe (nothing, after the kill above) lets go.
        for thread, pipe in ((self._reader, proc.stdout), (self._errors, proc.stderr),
                             (self._writer, proc.stdin)):
            if not thread.is_alive():
                try:
                    pipe.close()
                except (OSError, ValueError):
                    pass

    def describe(self) -> str:
        return "stdio"


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    """Send `sig` to the process's group (it leads one), else to the process."""
    try:
        if os.name == "posix":
            os.killpg(proc.pid, sig)
        else:                                    # pragma: no cover - no process groups
            proc.send_signal(sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _valid_id(value: object) -> bool:
    return isinstance(value, (str, int)) and not isinstance(value, bool)


# ── HTTP ─────────────────────────────────────────────────────────────────


def is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_token(token: str) -> str:
    """A bearer token as it will be sent: surrounding whitespace (a trailing
    newline from an environment file) removed, and ValueError, without
    showing the token, if what is left is empty or holds anything that cannot
    go in a header (spaces, control or non-ASCII characters)."""
    cleaned = token.strip()
    if not cleaned or not re.fullmatch(r"[\x21-\x7e]+", cleaned):
        raise ValueError("the bearer token is empty or holds characters that cannot be sent in "
                         "a header (spaces, control or non-ASCII characters)")
    return cleaned


def check_url(url: str) -> tuple[str, str, int, str]:
    """(scheme, host, port, path) of an MCP endpoint URL, or ValueError saying
    what is wrong with it. Plain http is for loopback hosts only; a URL may
    not carry a user name or password (a token has its own setting)."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as e:
        raise ValueError(f"not a valid URL: {e}") from None
    if parts.scheme not in ("http", "https"):
        raise ValueError("the URL must start with http:// or https://")
    host = parts.hostname
    if not host:
        raise ValueError("the URL has no host")
    if parts.username is not None or parts.password is not None:
        raise ValueError("the URL must not contain a user name or password")
    if parts.fragment:
        raise ValueError("the URL must not contain a #fragment")
    if parts.scheme == "http" and not is_loopback_host(host):
        raise ValueError("plain http is only allowed for localhost; use https")
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    return parts.scheme, host, port or (443 if parts.scheme == "https" else 80), path


class HttpConnection:
    """MCP over HTTP POST. Not a persistent connection: each message is its
    own request, so it is never `broken`; it only remembers the session id the
    server may issue at `initialize`."""

    def __init__(self, url: str, *, token: str | None = None,
                 max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
                 user_agent: str = "cortex-mcp-client"):
        self.url = url
        self.scheme, self.host, self.port, self.path = check_url(url)
        if token is not None and self.scheme != "https" and not is_loopback_host(self.host):
            raise ValueError("a token is only sent over https")        # unreachable via check_url
        self._token = check_token(token) if token is not None else None
        self.max_message_bytes = max_message_bytes
        self.user_agent = user_agent
        self._ids = itertools.count(1)
        self.session_id: str | None = None
        self.protocol_version: str | None = None
        self._closed = False
        self._dogs: set[_Watchdog] = set()
        self._dog_lock = threading.Lock()
        self._context = ssl.create_default_context() if self.scheme == "https" else None

    @property
    def broken(self) -> bool:
        return self._closed

    def describe(self) -> str:
        return "http"

    # ── one POST ─────────────────────────────────────────────────────────

    def _headers(self, extra: Mapping[str, str] | None) -> dict[str, str]:
        headers = {"Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream",
                   "User-Agent": self.user_agent}
        if self._token:
            headers["Authorization"] = "Bearer " + self._token
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            headers["MCP-Protocol-Version"] = self.protocol_version
        if extra:
            headers.update(extra)
        return headers

    def _open(self, timeout: float) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=max(timeout, 0.001),
                                               context=self._context)
        return http.client.HTTPConnection(self.host, self.port, timeout=max(timeout, 0.001))

    def _exchange(self, message: dict, timeout: float, headers: Mapping[str, str] | None,
                  expect_id: object | None, *, nested: bool = False) -> dict | None:
        """Send `message`; return the answer with id `expect_id` (None when
        no answer is expected). Raises McpClientError, and always within
        `timeout` seconds of starting: a socket timeout alone is per read, so
        a server that sends its headers a byte at a time would outlast it, and
        a watchdog shuts the socket when the time is up."""
        if self._closed:
            raise McpConnectionError("the connection is closed")
        data = json.dumps(message, separators=(",", ":")).encode("utf-8")
        if len(data) > MAX_OUTGOING_BYTES:
            raise McpClientError("the request is too large to send")
        deadline = time.monotonic() + max(timeout, 0.001)
        conn = self._open(timeout)
        dog = _Watchdog(conn)
        with self._dog_lock:
            self._dogs.add(dog)
        try:
            try:
                _connect_within(conn, deadline - time.monotonic())
                dog.start(deadline - time.monotonic())
                conn.request("POST", self.path, body=data, headers=self._headers(headers))
                response = conn.getresponse()
                if dog.fired:
                    # http.client takes headers cut off by a closed socket for
                    # complete ones; a response that arrived by the watchdog's
                    # shutdown is not one.
                    raise McpTimeout("the server did not answer in time")
                return self._read_answer(conn, response, expect_id, deadline, nested)
            except McpClientError:
                raise
            except Exception as e:                                       # noqa: BLE001
                # Anything the socket, TLS or http.client raises, including
                # what the watchdog's shutdown causes in the middle of a read.
                if dog.fired or isinstance(e, TimeoutError) or "timed out" in str(e):
                    raise McpTimeout("the server did not answer in time") from None
                raise McpConnectionError(
                    f"could not reach the server: {type(e).__name__}") from None
        finally:
            dog.cancel()
            with self._dog_lock:
                self._dogs.discard(dog)
            try:
                conn.close()
            except OSError:
                pass

    def _read_answer(self, conn: http.client.HTTPConnection,
                     response: http.client.HTTPResponse, expect_id: object | None,
                     deadline: float, nested: bool = False) -> dict | None:
        status = response.status
        if 300 <= status < 400:
            raise McpConnectionError(
                f"the server redirected (HTTP {status}); redirects are never followed")
        if status in (401, 403):
            raise McpAuthError(f"the server refused the credentials (HTTP {status})")
        if status == 404 and self.session_id:
            raise _SessionExpired("the server no longer knows this session")
        if status in (429, 503):
            raise McpBusyError(f"the server is busy (HTTP {status})")
        sid = response.getheader("Mcp-Session-Id")
        if sid and self.session_id is None and _SESSION_ID.fullmatch(sid):
            self.session_id = sid
        if expect_id is None and 200 <= status < 300:
            return None                      # a notification: any success will do (202 is specified)
        if status == 202:
            raise McpProtocolError("the server accepted a request but sent no answer")
        kind = (response.getheader("Content-Type") or "").split(";")[0].strip().lower()
        if status >= 400 and kind != "application/json":
            raise McpConnectionError(f"the server answered HTTP {status}")
        if status != 200 and status < 400:
            raise McpProtocolError(f"unexpected HTTP status {status}")
        if kind == "application/json":
            body = self._read_body(conn, response, deadline)
            try:
                payload = json.loads(body.decode("utf-8"))
            except (ValueError, RecursionError):
                raise McpProtocolError("the server's answer is not JSON") from None
            if status >= 400 and not isinstance(payload, dict):
                raise McpConnectionError(f"the server answered HTTP {status}")
            found = self._pick(payload, expect_id)
            if found is None and expect_id is not None:
                if status >= 400:
                    raise McpConnectionError(f"the server answered HTTP {status}")
                raise McpProtocolError("the server's answer does not match the request")
            return found
        if kind == "text/event-stream":
            return self._read_events(conn, response, expect_id, deadline, nested)
        raise McpProtocolError("the server's answer is neither JSON nor an event stream")

    @staticmethod
    def _pick(payload: object, expect_id: object | None) -> dict | None:
        """The answer to `expect_id` in a reply body (one message, or a batch)."""
        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            if isinstance(item, dict) and "method" not in item and item.get("id") == expect_id \
                    and ("result" in item or "error" in item):
                return item
        return None

    def _read_body(self, conn: http.client.HTTPConnection,
                   response: http.client.HTTPResponse, deadline: float) -> bytes:
        declared = response.getheader("Content-Length") or ""
        if declared.isascii() and declared.isdigit() and int(declared) > self.max_message_bytes:
            raise McpConnectionError("the server's answer is larger than the limit")
        chunks, size = [], 0
        for chunk in self._chunks(conn, response, deadline):
            size += len(chunk)
            if size > self.max_message_bytes:
                raise McpConnectionError("the server's answer is larger than the limit")
            chunks.append(chunk)
        return b"".join(chunks)

    def _chunks(self, conn: http.client.HTTPConnection, response: http.client.HTTPResponse,
                deadline: float):
        """The body as it arrives, each piece after one read of the socket
        (`read1`), so the deadline is checked between pieces. A plain `read(n)`
        keeps reading until it has n bytes, and a server that sends a byte at
        a time would then outlast any deadline: a socket timeout is per read."""
        while True:
            self._arm(conn, deadline)
            try:
                chunk = response.read1(8192)
            except TimeoutError:
                raise McpTimeout("the server did not answer in time") from None
            except (OSError, http.client.HTTPException):
                raise McpConnectionError("the connection broke while reading") from None
            if not chunk:
                if time.monotonic() >= deadline - 0.05:
                    raise McpTimeout("the server did not answer in time")   # the watchdog's shutdown
                if response.length:                     # fewer bytes than the server promised
                    raise McpConnectionError("the connection broke while reading")
                return
            yield chunk

    @staticmethod
    def _arm(conn: http.client.HTTPConnection, deadline: float) -> None:
        """Make the next read give up when the whole call's time is spent
        (a socket timeout alone is per read, which a slow trickle defeats)."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise McpTimeout("the server did not answer in time")
        if conn.sock is not None:
            conn.sock.settimeout(remaining)

    def _read_events(self, conn: http.client.HTTPConnection,
                     response: http.client.HTTPResponse, expect_id: object | None,
                     deadline: float, nested: bool = False) -> dict | None:
        """An event stream (SSE), read until the answer to `expect_id`. Lines
        end in LF, CRLF or a lone CR; a leading byte order mark is dropped; an
        event, and the whole stream, are bounded."""
        total = 0
        buffer = b""
        data: list[str] = []
        event_bytes = 0
        refused = 0
        first = True
        # The chunks of the stream, then None: the end, when a last bare CR is
        # a line end and not the first half of a CRLF.
        for chunk in itertools.chain(self._chunks(conn, response, deadline), (None,)):
            if chunk is not None:
                if first:
                    first = False
                    if chunk.startswith(b"\xef\xbb\xbf"):
                        chunk = chunk[3:]
                total += len(chunk)
                if total > self.max_message_bytes * 4:
                    raise McpConnectionError("the server's answer is larger than the limit")
                buffer += chunk
            while True:
                m = _EOL.search(buffer)
                if m is None or (chunk is not None and m.group() == b"\r"
                                 and m.end() == len(buffer)):
                    break                       # no complete line yet (a CR may be half a CRLF)
                line, buffer = buffer[:m.start()], buffer[m.end():]
                text = line.decode("utf-8", "replace")
                if text:
                    event_bytes += len(line)
                    if event_bytes > self.max_message_bytes:
                        raise McpConnectionError("the server's answer is larger than the limit")
                    if text.startswith("data:"):
                        data.append(text[5:].removeprefix(" "))
                    continue                    # id:, retry:, event:, comments
                event_bytes = 0
                if not data:
                    continue
                raw, data = "\n".join(data), []
                try:
                    message = json.loads(raw)
                except (ValueError, RecursionError):
                    continue
                found = self._pick(message, expect_id)
                if found is not None:
                    return found
                if not nested and refused < MAX_SERVER_REQUESTS:
                    refused += self._refuse_server_requests(message, deadline)
            if len(buffer) > self.max_message_bytes:
                raise McpConnectionError("the server's answer is larger than the limit")
        if expect_id is None:
            return None
        raise McpProtocolError("the event stream ended without the answer")

    def _refuse_server_requests(self, message: object, deadline: float) -> int:
        """Answer the requests the server sent inside a stream ("method not
        found", or `{}` for ping), each in a POST of its own, best effort and
        within what is left of the call's time. Returns how many were sent."""
        sent = 0
        for item in (message if isinstance(message, list) else [message])[:MAX_SERVER_REQUESTS]:
            if not (isinstance(item, dict) and "method" in item and "id" in item
                    and _valid_id(item["id"])):
                continue
            answer: dict[str, Any] = {"jsonrpc": "2.0", "id": item["id"]}
            if item.get("method") == "ping":
                answer["result"] = {}
            else:
                answer["error"] = {"code": -32601, "message": "Method not found"}
            left = deadline - time.monotonic()
            if left <= 0.05:
                break
            try:
                self._exchange(answer, min(2.0, left), None, None, nested=True)
            except McpClientError:
                pass
            sent += 1
        return sent

    # ── the connection interface ─────────────────────────────────────────

    def request(self, method: str, params: dict, timeout: float, *,
                headers: Mapping[str, str] | None = None) -> dict:
        rid = next(self._ids)
        answer = self._exchange({"jsonrpc": "2.0", "id": rid, "method": method,
                                 "params": params}, timeout, headers, rid)
        assert answer is not None
        return answer

    def notify(self, method: str, params: dict | None = None, *,
               headers: Mapping[str, str] | None = None) -> None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self._exchange(message, 10.0, headers, None)

    def close(self) -> None:
        """Tell the server the session is over (a DELETE, which servers may
        refuse), then stop. Idempotent, and bounded: the DELETE has two
        seconds in all."""
        if self._closed:
            return
        sid, self._closed = self.session_id, True
        with self._dog_lock:
            running = list(self._dogs)
        for dog in running:                      # whatever is in flight ends now
            dog.fire()
        if not sid:
            return
        conn = self._open(2.0)
        dog = _Watchdog(conn)
        deadline = time.monotonic() + 2.0
        try:
            _connect_within(conn, 2.0)
            dog.start(deadline - time.monotonic())
            headers = {"Mcp-Session-Id": sid, "User-Agent": self.user_agent}
            if self._token:
                headers["Authorization"] = "Bearer " + self._token
            if self.protocol_version:
                headers["MCP-Protocol-Version"] = self.protocol_version
            conn.request("DELETE", self.path, headers=headers)
            conn.getresponse().read1(1024)
        except Exception:                                            # noqa: BLE001 - best effort
            pass
        finally:
            dog.cancel()
            try:
                conn.close()
            except OSError:
                pass


def _connect_within(conn: http.client.HTTPConnection, seconds: float) -> None:
    """`conn.connect()` that gives up after `seconds`. Name resolution is not
    interruptible and the socket timeout does not cover it, so the connect runs
    in a thread that is abandoned (and closes the connection if it ever
    finishes) when the time is up."""
    outcome: dict[str, Any] = {}

    def run() -> None:
        try:
            conn.connect()
        except BaseException as e:                                   # noqa: BLE001
            outcome["error"] = e
        finally:
            outcome["done"] = True
            if outcome.get("abandoned"):
                try:
                    conn.close()
                except OSError:
                    pass

    thread = threading.Thread(target=run, name="cortex-mcp-client-connect", daemon=True)
    thread.start()
    thread.join(max(seconds, 0.001))
    if not outcome.get("done"):
        outcome["abandoned"] = True
        if outcome.get("done"):                       # finished while we decided
            try:
                conn.close()
            except OSError:
                pass
        raise McpTimeout("the server did not answer in time")
    if "error" in outcome:
        raise outcome["error"]


class _Watchdog:
    """Shuts a connection's socket when time runs out. A socket timeout is
    per read; this is for the whole exchange, whatever phase it is in."""

    def __init__(self, conn: http.client.HTTPConnection):
        self._conn = conn
        self._timer: threading.Timer | None = None
        self.fired = False

    def start(self, seconds: float) -> None:
        if self.fired:
            return
        self._timer = threading.Timer(max(seconds, 0.001), self.fire)
        self._timer.daemon = True
        self._timer.start()

    def fire(self) -> None:
        self.fired = True
        sock = self._conn.sock
        if sock is not None:
            try:
                # The base class's shutdown: an SSLSocket's own would drop its
                # TLS object under a read that is using it.
                socket.socket.shutdown(sock, socket.SHUT_RDWR)
            except OSError:
                pass

    def cancel(self) -> None:
        if self._timer is not None:
            self._timer.cancel()


# ── the protocol ─────────────────────────────────────────────────────────


class McpClient:
    """The protocol on top of a connection: the handshake, the tool list, and
    `tools/call`, with the connection made when first needed and made again
    after it breaks.

    `connect` makes a new connection each time it is called. `mode`:

    - "handshake" (default): `initialize`, at the newest revision from
      2024-11-05 to 2025-11-25 the server also speaks. Every server in use
      today speaks one of them.
    - "stateless": the 2026-07-28 revision: no handshake, an envelope on every
      request.
    - "auto": ask `server/discover`; a server that does not answer it is
      started again and spoken to with `initialize`.

    Thread-safe. Calls on one client share one connection."""

    def __init__(self, connect: Callable[[], Any], *, mode: str = "handshake",
                 client_name: str = "cortex", client_version: str = "0",
                 connect_timeout_s: float = 30.0, discover_timeout_s: float = 10.0):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        self._connect = connect
        self.mode = mode
        self._info = {"name": client_name, "version": client_version}
        self.connect_timeout_s = connect_timeout_s
        self.discover_timeout_s = discover_timeout_s      # "auto": how long the probe may take
        self._cond = threading.Condition()
        self._conn: Any = None
        self._building: Any = None                   # the connection being made, if any
        self._connecting = False
        self._epoch = 0                              # which attempt to connect this is
        self._failure: tuple[int, str] | None = None  # (epoch, why) of the last attempt that failed
        self._waiting = 0
        self._stderr: list[str] = []                 # the tail of the last server's stderr
        self._closed = False
        self.version: str = ""
        self.era: str = ""
        self.server_info: dict = {}
        self._tools: list[dict] | None = None
        self._found: dict[str, tuple] = {}           # tool name -> (tool, other names, truncated)
        self._tools_expire = math.inf
        self.tools_generation = 0                    # changes whenever the tool list is read again

    # ── connection management ────────────────────────────────────────────

    def _ready(self, deadline: float) -> Any:
        """A connection that has been through the handshake. One thread makes
        it; at most MAX_START_WAITERS others wait for it, up to their own
        deadline (and are told so, with McpStarting, when it is not ready by
        then: that is not the server failing). Calls that waited for an
        attempt that failed fail with it, at once, instead of each starting
        another: a server that dies at start is started once per wave of
        calls, not once per call."""
        waited: int | None = None
        with self._cond:
            while True:
                if self._closed:
                    raise McpConnectionError("the client is closed")
                conn = self._conn
                if conn is not None and not conn.broken:
                    return conn
                if not self._connecting:
                    failure = self._failure
                    if waited is not None and failure is not None and failure[0] == waited:
                        raise McpConnectionError(f"the server could not be started: {failure[1]}")
                    self._connecting = True
                    self._epoch += 1
                    epoch = self._epoch
                    break
                if waited is None:
                    if self._waiting >= MAX_START_WAITERS:
                        raise McpStarting("the server is still starting")
                    waited = self._epoch
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise McpStarting("the server is still starting")
                self._waiting += 1
                try:
                    self._cond.wait(remaining)
                finally:
                    self._waiting -= 1
        try:
            conn = self._establish(time.monotonic() + self.connect_timeout_s)
        except BaseException as e:
            with self._cond:
                self._connecting = False
                self._failure = (epoch, str(e) if isinstance(e, McpClientError)
                                 else type(e).__name__)
                self._cond.notify_all()
            raise
        with self._cond:
            self._connecting = False
            if self._closed:
                _close(conn)
                self._cond.notify_all()
                raise McpConnectionError("the client is closed")
            self._conn = conn
            self._cond.notify_all()
        return conn

    def _track(self, conn: Any) -> Any:
        """Note `conn` as the one being made, so `close()` can end it, or end
        it now if the client was closed meanwhile."""
        with self._cond:
            if self._closed:
                _close(conn)
                raise McpConnectionError("the client is closed")
            self._building = conn
        return conn

    def _drop(self, conn: Any) -> None:
        """End a connection that did not make it; keep what its stderr said."""
        tail = getattr(conn, "stderr_tail", None)
        if tail:
            self._stderr = list(tail)[-3:]
        with self._cond:
            if self._building is conn:
                self._building = None
        _close(conn)

    def recent_stderr(self) -> list[str]:
        """The last few lines the server wrote to stderr, cleaned: what to look
        at when it fails."""
        conn = self._conn
        tail = getattr(conn, "stderr_tail", None)
        return list(tail)[-3:] if tail else list(self._stderr)

    def _forget_tools(self) -> None:
        self._tools = None
        self._found.clear()
        self._tools_expire = math.inf
        self.tools_generation += 1

    def _establish(self, deadline: float) -> Any:
        self._forget_tools()
        old, self._conn = self._conn, None
        if old is not None:
            self._drop(old)
        if self.mode in ("stateless", "auto"):
            conn = self._track(self._connect())
            try:
                # "auto" gives the probe a time of its own: a server that never
                # answers `server/discover` must leave time to try `initialize`.
                probe = (deadline if self.mode == "stateless"
                         else min(deadline, time.monotonic() + self.discover_timeout_s))
                self._discover(conn, probe)
                self._built(conn)
                return conn
            except McpClientError as e:
                self._drop(conn)
                if self.mode == "stateless" or self._closed:
                    raise
                log.info("MCP server does not speak 2026-07-28 (%s); using initialize", e)
        conn = self._track(self._connect())
        try:
            self._initialize(conn, deadline)
            self._built(conn)
            return conn
        except BaseException:
            self._drop(conn)
            raise

    def _built(self, conn: Any) -> None:
        with self._cond:
            if self._building is conn:
                self._building = None

    def _initialize(self, conn: Any, deadline: float) -> None:
        wanted = HANDSHAKE_VERSIONS[-1]
        for attempt in (1, 2):
            try:
                result = _result(conn.request("initialize", {
                    "protocolVersion": wanted, "capabilities": {}, "clientInfo": self._info},
                    _left(deadline)))
                break
            except McpRemoteError as e:
                # A server that refuses the revision asked for may say which it
                # speaks (`data.supported`): ask for the newest of those we do.
                mutual = _mutual_versions(e.data)
                if attempt == 2 or e.code not in (-32602, -32022) or not mutual:
                    raise
                wanted = mutual[-1]
        version = result.get("protocolVersion")
        if version not in HANDSHAKE_VERSIONS:
            raise McpProtocolError(
                f"the server speaks protocol revision {clean(version, 40)!r}, which this "
                "client does not")
        self.version, self.era = version, "handshake"
        info = result.get("serverInfo")
        self.server_info = ({k: clean(v, 80) for k, v in info.items()
                             if k in ("name", "version") and isinstance(v, str)}
                            if isinstance(info, dict) else {})
        if hasattr(conn, "protocol_version"):
            conn.protocol_version = version
        conn.notify("notifications/initialized")

    def _discover(self, conn: Any, deadline: float) -> None:
        result = self._rpc(conn, "server/discover", {}, deadline, modern=True)
        versions = result.get("supportedVersions")
        if not isinstance(versions, list) or MODERN_VERSION not in versions:
            raise McpProtocolError("the server does not speak protocol revision 2026-07-28")
        self.version, self.era = MODERN_VERSION, "modern"
        meta = result.get("_meta")
        info = meta.get(_META + "serverInfo") if isinstance(meta, dict) else None
        self.server_info = ({k: clean(v, 80) for k, v in info.items()
                             if k in ("name", "version") and isinstance(v, str)}
                            if isinstance(info, dict) else {})

    def _rpc(self, conn: Any, method: str, params: dict, deadline: float, *,
             modern: bool | None = None) -> dict:
        """One request on `conn`, in the revision in force; the result."""
        modern = (self.era == "modern") if modern is None else modern
        headers = None
        if modern:
            params = {**params, "_meta": {PROTOCOL_VERSION_KEY: MODERN_VERSION,
                                          CLIENT_CAPABILITIES_KEY: {},
                                          CLIENT_INFO_KEY: self._info}}
            headers = {"MCP-Protocol-Version": MODERN_VERSION, "Mcp-Method": method}
            if method == "tools/call" and isinstance(params.get("name"), str):
                headers["Mcp-Name"] = _header_value(params["name"])
                if conn.describe() == "http":
                    headers.update(self._param_headers(params, deadline))
        result = _result(conn.request(method, params, _left(deadline), headers=headers))
        if modern:
            kind = result.get("resultType", "complete")
            if kind != "complete":
                raise McpProtocolError(
                    f"the server asked for another round trip (resultType {clean(kind, 40)!r}), "
                    "which cortex does not do")
        return result

    def _call(self, method: str, params: dict, timeout_s: float) -> dict:
        deadline = time.monotonic() + timeout_s
        for attempt in (1, 2):
            conn = self._ready(deadline)
            if time.monotonic() >= deadline:
                # The call's own time went on making the connection. The
                # connection is kept for the next call, and a slow start is not
                # a failure of the server.
                raise McpStarting("the server took longer to start than the call was given")
            try:
                return self._rpc(conn, method, params, deadline)
            except _SessionExpired:
                # The server forgot the session (it restarted): start another
                # once; a second time is a fault.
                with self._cond:
                    if self._conn is conn:
                        self._conn = None
                _close(conn)
                if attempt == 2:
                    raise McpProtocolError("the server keeps losing the session") from None
        raise AssertionError("unreachable")                  # pragma: no cover

    # ── what the brain uses ──────────────────────────────────────────────

    def _fresh(self) -> bool:
        """Whether what was read of the tool list is still good: the connection
        it came from is alive, the server has not said the list changed, and
        (2026-07-28) its `ttlMs` has not run out."""
        conn = self._conn
        if conn is None or conn.broken:
            return False
        changed = getattr(conn, "list_changed", None)
        if changed is not None and changed.is_set():
            changed.clear()
            self._forget_tools()
            return False
        if time.monotonic() >= self._tools_expire:
            self._forget_tools()
            return False
        return True

    def _note_ttl(self, result: dict) -> None:
        """`ttlMs` says how long a stateless server's tool list may be kept.
        It is honoured, with a floor of TOOLS_TTL_FLOOR_S: the list is read
        here only to check the call about to be made, and a server that says
        "do not keep it" should not cost a second request for every query."""
        ttl = result.get("ttlMs")
        if self.era == "modern" and isinstance(ttl, (int, float)) and not isinstance(ttl, bool) \
                and ttl >= 0:
            self._tools_expire = time.monotonic() + max(ttl / 1000.0, TOOLS_TTL_FLOOR_S)

    def _pages(self, timeout_s: float):
        """The pages of `tools/list`, at most MAX_TOOL_PAGES; True after the
        last when there were more."""
        deadline = time.monotonic() + timeout_s
        cursor = None
        for _ in range(MAX_TOOL_PAGES):
            params = {} if cursor is None else {"cursor": cursor}
            result = self._call("tools/list", params, max(deadline - time.monotonic(), 0.001))
            page = result.get("tools")
            if not isinstance(page, list):
                raise McpProtocolError("tools/list did not answer with a list of tools")
            self._note_ttl(result)
            yield [t for t in page if isinstance(t, dict) and isinstance(t.get("name"), str)]
            cursor = result.get("nextCursor")
            if not isinstance(cursor, str) or not cursor:
                return
        yield None                                            # more pages than are read

    def tools(self, timeout_s: float = 10.0) -> list[dict]:
        """The server's tools (at most MAX_TOOLS, from at most MAX_TOOL_PAGES
        pages), kept while `_fresh`."""
        if self._tools is not None and self._fresh():
            return self._tools
        tools: list[dict] = []
        for page in self._pages(timeout_s):
            if page is None:
                break
            tools.extend(page)
            if len(tools) >= MAX_TOOLS:
                del tools[MAX_TOOLS:]
                break
        self._tools = tools
        return tools

    def find_tool(self, name: str, timeout_s: float = 10.0) -> tuple[dict | None, list[str], bool]:
        """(the tool called `name` or None, the names of up to a dozen others,
        whether the listing was cut short). Pages are read only until the tool
        is found and only that tool is kept, so a server that lists a million
        tools costs what one page does."""
        cached = self._found.get(name)
        if cached is not None and self._fresh():
            return cached
        found: dict | None = None
        names: list[str] = []
        truncated = False
        for page in self._pages(timeout_s):
            if page is None:
                truncated = True
                break
            for tool in page:
                if tool["name"] == name:
                    found = tool
                elif len(names) < 12:
                    names.append(clean(tool["name"], 40))
            if found is not None:
                break
        answer = (found, names, truncated)
        self._found[name] = answer
        self.tools_generation += 1
        return answer

    def _param_headers(self, params: dict, deadline: float) -> dict[str, str]:
        """The `Mcp-Param-*` headers a stateless HTTP `tools/call` carries: for
        each argument its tool's schema marks `x-mcp-header`, the value, so
        that a gateway can route on it without reading the body."""
        name = params.get("name")
        if not isinstance(name, str):
            return {}
        tool, _, _ = self.find_tool(name, max(deadline - time.monotonic(), 0.001))
        if tool is None:
            return {}
        return mcp_param_headers(tool.get("inputSchema"), params.get("arguments") or {})

    def call_tool(self, name: str, arguments: dict, timeout_s: float) -> dict:
        """`tools/call`; the result object (`content`, `isError`, ...)."""
        result = self._call("tools/call", {"name": name, "arguments": arguments}, timeout_s)
        return result

    def describe(self) -> dict:
        conn = self._conn
        return {"connected": conn is not None and not conn.broken,
                "transport": conn.describe() if conn is not None else None,
                "protocol": self.version or None, "server": dict(self.server_info) or None}

    def close(self) -> None:
        """End the connection, and one that is still being made (a server that
        has been started and has not yet answered `initialize`)."""
        with self._cond:
            self._closed = True
            conn, self._conn = self._conn, None
            building, self._building = self._building, None
            self._cond.notify_all()
        _close(conn)
        _close(building)


def _close(conn: Any) -> None:
    close = getattr(conn, "close", None)
    if callable(close):
        try:
            close()
        except Exception:                                     # noqa: BLE001 - best effort
            pass


def _left(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise McpTimeout("the server did not answer in time")
    return left


def _result(message: object) -> dict:
    """The `result` object of an answer, or the error it holds as an
    McpRemoteError."""
    if not isinstance(message, dict):
        raise McpProtocolError("the server sent an answer that is not an object")
    error = message.get("error")
    if error is not None:
        if not isinstance(error, dict) or isinstance(error.get("code"), bool) \
                or not isinstance(error.get("code"), int):
            raise McpProtocolError("the server sent an error that is not a JSON-RPC error")
        remote = error.get("message")
        log.info("MCP server error %s: %s", error["code"], clean(remote))
        raise McpRemoteError(error["code"], clean(remote), error.get("data"))
    result = message.get("result")
    if not isinstance(result, dict):
        raise McpProtocolError("the server's answer has no result object")
    return result


def _header_value(name: str) -> str:
    """A tool name as an HTTP header value: as is when it is plain ASCII, else
    the base64 form the 2026-07-28 revision defines."""
    if name.isascii() and name.isprintable() and not name.startswith("=?"):
        return name
    return "=?base64?" + base64.b64encode(name.encode("utf-8")).decode("ascii") + "?="


def _mutual_versions(data: object) -> list[str]:
    """The handshake revisions both a refusing server's `data.supported` and
    this client name, oldest first."""
    supported = data.get("supported") if isinstance(data, dict) else None
    if not isinstance(supported, list):
        return []
    return sorted(v for v in HANDSHAKE_VERSIONS if v in supported)


_TOKEN = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_BASE64_SENTINEL = re.compile(r"=\?base64\?.*\?=", re.S)
_HEADER_SAFE = re.compile(r"[\x20-\x7e]*")
_PARAM_TYPES = ("string", "integer", "boolean")


def encode_header_value(value: str) -> str:
    """A value as an HTTP header value: as is when it is printable ASCII with
    no leading or trailing space and does not look like the encoded form,
    else wrapped as `=?base64?...?=`."""
    if (_HEADER_SAFE.fullmatch(value) and value == value.strip()
            and not _BASE64_SENTINEL.fullmatch(value)):
        return value
    return "=?base64?" + base64.b64encode(value.encode("utf-8")).decode("ascii") + "?="


def mcp_param_headers(schema: object, arguments: Mapping[str, Any]) -> dict[str, str]:
    """`Mcp-Param-<name>: value` for each property of a tool's input schema
    that carries `x-mcp-header: <name>` (2026-07-28), taken from `arguments`.
    Only properties reached through plain `properties` from the root count.
    An annotation that is not valid (not a token, on a type other than
    string, integer or boolean, or repeated) raises McpProtocolError: such a
    tool is not one to call."""
    out: dict[str, str] = {}
    seen: set[str] = set()

    def walk(node: object, values: object, depth: int) -> None:
        props = node.get("properties") if isinstance(node, dict) else None
        if not isinstance(props, dict) or depth > 8:
            return
        for key, prop in props.items():
            if not isinstance(prop, dict):
                continue
            value = values.get(key) if isinstance(values, Mapping) else None
            token = prop.get("x-mcp-header")
            if token is not None:
                if not isinstance(token, str) or not _TOKEN.fullmatch(token) \
                        or prop.get("type") not in _PARAM_TYPES or token.lower() in seen:
                    raise McpProtocolError(
                        f"the tool marks argument {clean(key, 40)!r} with an x-mcp-header that "
                        "is not valid; it is not called")
                seen.add(token.lower())
                if value is not None and not isinstance(value, (dict, list)):
                    text = ("true" if value else "false") if isinstance(value, bool) else str(value)
                    out["Mcp-Param-" + token] = encode_header_value(text)
            walk(prop, value, depth + 1)

    walk(schema, arguments, 0)
    return out
