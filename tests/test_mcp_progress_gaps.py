"""Gaps in the tests of progress over MCP, found by mutating the code: the
revision boundaries of `message`, which count is which, a router stand-in that
meets a token, the stdio worker that must not wait for a blocked writer, the
HTTP event stream's write bound, status and bookkeeping, a failure before the
stream began, and `[mcp] progress` as the config and both commands read it.

Nothing here sleeps for a fixed time: waits poll for a condition, with a limit
that only a broken build reaches."""
import asyncio
import io
import json
import os
import socket
import textwrap
import threading
import time

import pytest

from cortex import GateConfig, Router
from cortex import __main__ as cli
from cortex.adapters.base import Brain, Result
from cortex.config import ConfigError, load, parse
from cortex.interfaces import mcp_http, mcp_stdio
from cortex.interfaces.mcp_protocol import McpServer, Session
from cortex.interfaces.mcp_stdio import _Writer, run
from cortex.limits import ServerLimits
from cortex.router.gate import Gate
from cortex.server import serve_background
from cortex.trust import Trust

INTENTS = ("factual", "relational", "conceptual", "synthesis", "ambiguous")
LIMIT_S = 10.0                       # how long a wait may take before the build is called broken


class Store(Brain):
    trust = Trust.INTERNAL

    def __init__(self, name, origin, text="Alice runs engineering", copies=1):
        super().__init__()
        self.name = name
        self.competence = {i: 0.9 for i in INTENTS}
        self._origin, self._text, self._copies = origin, text, copies
        self.calls = 0

    def search(self, query, limit=5):
        self.calls += 1
        return [Result(id=f"{self._origin}{i}" if self._copies > 1 else self._origin,
                       text=f"{self._text}{i}" if self._copies > 1 else self._text,
                       score=1.0, origin=f"{self._origin}{i}" if self._copies > 1 else self._origin)
                for i in range(self._copies)]


def make_router(cheap=("first",), **store_kwargs):
    brains = {"first": Store("first", "docs/a", **store_kwargs),
              "second": Store("second", "docs/b", **store_kwargs),
              "third": Store("third", "docs/a", **store_kwargs)}
    gate = Gate(GateConfig(cheap_tier=cheap, authoritative={}),
                {n: dict(b.competence) for n, b in brains.items()})
    return Router(brains, gate=gate)


@pytest.fixture
def router():
    r = make_router()
    yield r
    r.close()


def call(id=1, token="tok", widen=True):
    arguments = {"query": "Alice"}
    if widen:
        arguments["accuracy_hint"] = "high"
    params = {"name": "recall", "arguments": arguments}
    if token is not None:
        params["_meta"] = {"progressToken": token}
    return {"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": params}


INIT = {"jsonrpc": "2.0", "id": 0, "method": "initialize",
        "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                   "clientInfo": {"name": "t", "version": "1"}}}


def session(server, version="2025-11-25"):
    s = Session()
    server.handle({**INIT, "params": {**INIT["params"], "protocolVersion": version}}, session=s)
    return s


def wait_for(condition, what, limit=LIMIT_S):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {what}")


# ── the protocol core ────────────────────────────────────────────────────


@pytest.mark.parametrize("version, has_message", [
    ("2024-11-05", False), ("2025-03-26", True), ("2025-06-18", True), ("2025-11-25", True)])
def test_the_message_comes_with_the_revision_that_defined_it(router, version, has_message):
    server = McpServer(router)
    notes = []
    server.handle(call(), session=session(server, version), notify=notes.append)
    assert ("message" in notes[0]["params"]) is has_message


@pytest.mark.parametrize("results, more, text", [
    (3, 2, "The first stores answered (3 passages); asking 2 more"),
    (1, 4, "The first stores answered (1 passage); asking 4 more"),
    (0, 1, "The first stores answered (0 passages); asking 1 more")])
def test_the_message_says_passages_then_stores(router, results, more, text):
    class Says:
        def recall(self, query, on_progress=None, **kwargs):
            on_progress({"stage": "escalating", "results": results, "more_stores": more})
            return router.recall(query, **kwargs)

    server = McpServer(Says())
    notes = []
    server.handle(call(), session=session(server), notify=notes.append)
    assert notes[0]["params"]["message"] == text


def test_a_router_stand_in_without_the_argument_is_not_given_it_when_there_is_no_transport(router):
    class Narrow:
        def recall(self, query, limit=5, gate="auto", accuracy_hint=None, principal=None,
                   deadline_ms=None):
            return router.recall(query, limit, gate, accuracy_hint, principal, deadline_ms)

    server = McpServer(Narrow())
    answer = server.handle(call(token="t"), session=session(server))     # a token, nobody to tell
    assert "result" in answer and answer["result"]["isError"] is False


# ── the router's callback ────────────────────────────────────────────────


def test_the_count_is_what_the_first_stores_returned_not_what_was_fused():
    router = make_router(cheap=("first", "third"))     # both return the same passage
    try:
        seen = []
        response = router.recall("Alice", accuracy_hint="high", on_progress=seen.append)
        assert seen == [{"stage": "escalating", "results": 2, "more_stores": 1}]
        assert response.brains_called == ["first", "third", "second"]
    finally:
        router.close()


def test_nothing_is_said_when_there_is_no_store_left_to_ask():
    router = make_router(cheap=("first", "second", "third"))
    try:
        seen = []
        response = router.recall("Alice", accuracy_hint="high", on_progress=seen.append)
        assert seen == [] and len(response.brains_called) == 3
    finally:
        router.close()


# ── stdio ────────────────────────────────────────────────────────────────


class _Pipe:
    """A stdout that holds back a write for the line it is told to hold."""

    def __init__(self, hold):
        self.hold = hold
        self.held = threading.Event()
        self.go = threading.Event()
        self.lines = []
        self._lock = threading.Lock()

    def write(self, data):
        if self.hold in data:
            self.held.set()
            assert self.go.wait(LIMIT_S * 3)
        with self._lock:
            self.lines.append(data)

    def flush(self):
        pass

    def methods(self):
        with self._lock:
            return [json.loads(line).get("method") for line in self.lines]


def test_a_worker_does_not_wait_for_another_answer_that_is_being_written(router):
    router.gate.config.tau_low = 0.0                       # a call without a hint stops at once
    r_in, w_in = os.pipe()
    stdin, feed = os.fdopen(r_in, "rb"), os.fdopen(w_in, "wb")
    stdout = _Pipe(hold=b'"id":7,')
    server_thread = threading.Thread(
        target=run, args=(McpServer(router), stdin, stdout), kwargs={"workers": 2})

    def send(message):
        feed.write(json.dumps(message).encode() + b"\n")
        feed.flush()

    server_thread.start()
    try:
        send(INIT)
        send(call(id=7, token=None, widen=False))          # its answer is held in the pipe
        assert stdout.held.wait(LIMIT_S)
        send(call(id=8, token="t8"))                        # widens, and so has progress to send
        wait_for(lambda: router.brains["second"].calls == 1,
                 "the second call to ask the other stores while the first answer was held")
        assert "notifications/progress" not in stdout.methods()    # dropped, not waited for
    finally:
        stdout.go.set()
        feed.close()
        server_thread.join(LIMIT_S)
    assert not server_thread.is_alive()
    methods = stdout.methods()
    assert methods.count(None) == 3 and "notifications/progress" not in methods


def test_a_stream_that_is_broken_is_not_written_to_for_progress():
    class Stream(io.BytesIO):
        pass

    stream = Stream()
    writer = _Writer(stream)
    writer.broken = True
    assert writer.send_nowait({"a": 1}) is False
    assert stream.getvalue() == b""


def test_a_progress_line_is_flushed_not_left_in_a_buffer():
    class Buffered:
        def __init__(self):
            self.pending, self.sent = b"", b""

        def write(self, data):
            self.pending += data

        def flush(self):
            self.sent, self.pending = self.sent + self.pending, b""

    stream = Buffered()
    assert _Writer(stream).send_nowait({"a": 1}) is True
    assert stream.sent == b'{"a":1}\n' and stream.pending == b""


# ── the event stream, without a socket ───────────────────────────────────


def fake_handler(write=None):
    log = {"writes": [], "timeouts": [], "statuses": []}

    class Handler:
        timeout = 30
        close_connection = False

        class connection:
            @staticmethod
            def settimeout(value):
                log["timeouts"].append(value)

        class wfile:
            @staticmethod
            def write(data):
                if write is not None:
                    raise write
                log["writes"].append(data)

            @staticmethod
            def flush():
                pass

        def _count(self, code):
            log["statuses"].append(code)

        def send_response(self, code):
            pass

        def send_header(self, name, value):
            pass

        def end_headers(self):
            pass

    return Handler(), log


def test_a_write_is_bounded_to_a_second_and_the_read_timeout_comes_back():
    handler, log = fake_handler()
    stream = mcp_http._EventStream(handler)
    stream.send({"a": 1})
    assert mcp_http._EVENT_WRITE_TIMEOUT_S <= 1.0
    assert log["timeouts"] == [mcp_http._EVENT_WRITE_TIMEOUT_S, handler.timeout]
    assert handler.close_connection is True              # the body is delimited by the close
    assert log["statuses"] == [200]                       # counted once, as the stream begins
    stream.send({"b": 2})
    assert log["statuses"] == [200] and len(log["writes"]) == 2


@pytest.mark.parametrize("error", [BrokenPipeError("gone"), ConnectionResetError("gone"),
                                   TimeoutError("slow"), ValueError("closed file")])
def test_any_failed_write_ends_the_stream(error):
    handler, log = fake_handler(write=error)
    stream = mcp_http._EventStream(handler)
    stream.send({"a": 1})
    assert stream.dead and stream.started
    assert log["timeouts"][-1] == handler.timeout


def test_finishing_without_an_answer_writes_nothing_and_closes():
    handler, log = fake_handler()
    stream = mcp_http._EventStream(handler)
    stream.finish(None)
    assert log["writes"] == [] and not stream.started and handler.close_connection is True


# ── the event stream over a socket ───────────────────────────────────────


def start(router, *, small_send_buffer=False, **kwargs):
    httpd, port = serve_background(router, mcp=McpServer(router), **kwargs)
    if small_send_buffer:
        accept = httpd.get_request

        def get_request():
            conn, addr = accept()
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            return conn, addr

        httpd.get_request = get_request
    return httpd, port


def post(port, body, receive_buffer=None):
    s = socket.socket()
    if receive_buffer:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, receive_buffer)
    s.connect(("127.0.0.1", port))
    data = json.dumps(body).encode()
    s.sendall(b"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
              b"Accept: application/json, text/event-stream\r\nMCP-Protocol-Version: 2025-11-25\r\n"
              b"Content-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data)
    return s


def read_all(s):
    s.settimeout(LIMIT_S)
    out = b""
    while True:
        chunk = s.recv(65536)
        if not chunk:
            return out
        out += chunk


def test_a_client_that_never_reads_cannot_hold_the_call_or_its_places():
    router = make_router(text="x" * 19000, copies=5)        # an answer far bigger than the buffers
    httpd, port = start(router, small_send_buffer=True,
                        limits=ServerLimits(max_connections=4, max_inflight_per_caller=1))
    slots = httpd.RequestHandlerClass.mcp_slots
    silent = None
    try:
        silent = post(port, call(id=1), receive_buffer=1024)     # asks, then never reads
        wait_for(lambda: slots._value < mcp_http.MAX_CONCURRENT, "the request to be taken up")
        wait_for(lambda: slots._value == mcp_http.MAX_CONCURRENT and not httpd._conns,
                 "the MCP slot and the connection to be given back", limit=8.0)
        # ... and with it the caller's place: one more call from the same address is served
        s = post(port, call(id=2, token=None))
        assert read_all(s).startswith(b"HTTP/1.0 200")
        s.close()
    finally:
        if silent is not None:
            silent.close()
        httpd.shutdown()
        httpd.server_close()
        router.close()


def test_a_failure_before_any_notification_is_a_plain_500_not_a_stream():
    class Dies:
        def recall(self, query, **kwargs):
            raise SystemExit("a brain did something terrible")

    router = make_router()
    httpd, port = serve_background(router, mcp=McpServer(Dies()))
    try:
        s = post(port, call(id=3))                         # eligible for a stream, and sends none
        out = read_all(s)
        s.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()
    head, _, body = out.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.0 500") and out.count(b"HTTP/1.") == 1
    assert b"content-type: application/json" in head.lower()
    assert json.loads(body)["error"]["code"] == -32603 and b"terrible" not in out


def test_the_stream_is_counted_once_as_a_200_on_the_mcp_route():
    class Metrics:
        def __init__(self):
            self.seen = []

        def record_http(self, route, code):
            self.seen.append((route, code))

    metrics = Metrics()
    router = make_router()
    httpd, port = serve_background(router, mcp=McpServer(router), metrics=metrics)
    try:
        s = post(port, call(id=4))
        assert b"notifications/progress" in read_all(s)
        s.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()
    assert metrics.seen == [("/mcp", 200)]


# ── the switch, in the config and in both commands ───────────────────────

BRAINS = '[brains.kg]\nkind = "demo-kg"\n'


def config(tmp_path, mcp="", server="", name="cortex.toml"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(server) + textwrap.dedent(mcp) + BRAINS)
    return path


def test_progress_is_on_by_default_and_the_config_can_turn_it_off(tmp_path):
    default = config(tmp_path, name="default.toml")
    on = config(tmp_path, "[mcp]\nprogress = true\n", name="on.toml")
    off = config(tmp_path, "[mcp]\nprogress = false\n", name="off.toml")
    assert [parse(p).mcp_progress for p in (default, on, off)] == [True, True, False]
    for path, expected in ((default, True), (off, False)):
        d = load(path)
        try:
            assert d.mcp_progress is expected
        finally:
            d.close()


def test_progress_must_be_true_or_false(tmp_path):
    with pytest.raises(ConfigError):
        parse(config(tmp_path, '[mcp]\nprogress = "no"\n'))


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("progress, expected", [(None, True), ("true", True), ("false", False)])
def test_serve_hands_the_switch_to_the_mcp_server(monkeypatch, tmp_path, streaming, progress,
                                                  expected):
    seen = []
    monkeypatch.setattr("cortex.server.serve", lambda router, **kw: seen.append(kw))
    monkeypatch.setattr("cortex.streaming_server.serve_streaming",
                        lambda router, **kw: seen.append(kw))
    mcp = "" if progress is None else f"[mcp]\nprogress = {progress}\n"
    path = config(tmp_path, mcp, f"[server]\nstreaming = {str(streaming).lower()}\n")
    assert cli.main(["serve", "--config", str(path), "--port", "0"]) == 0
    assert len(seen) == 1 and seen[0]["mcp"].progress is expected


def test_serve_without_a_config_sends_progress(monkeypatch):
    seen = []
    monkeypatch.setattr("cortex.server.serve", lambda router, **kw: seen.append(kw))
    assert cli.main(["serve", "--port", "0"]) == 0
    assert seen[0]["mcp"].progress is True


@pytest.mark.parametrize("progress, expected", [(None, True), ("false", False)])
def test_the_mcp_command_hands_the_switch_to_the_server(monkeypatch, tmp_path, progress, expected):
    seen = []
    monkeypatch.setattr(mcp_stdio, "run", lambda server, i, o, **kw: seen.append(server) or True)
    path = config(tmp_path, "" if progress is None else f"[mcp]\nprogress = {progress}\n")
    assert cli.main(["mcp", "--config", str(path)]) == 0
    assert seen[0].progress is expected
    seen.clear()
    if progress is None:
        assert cli.main(["mcp"]) == 0                       # no config at all
        assert seen[0].progress is True


# ── a real client, several calls on one connection ───────────────────────

mcp_sdk = pytest.importorskip("mcp")
httpx2 = pytest.importorskip("httpx2")


@pytest.mark.parametrize("mode", ["auto", "legacy", "2026-07-28"])
def test_concurrent_calls_on_one_client_each_get_their_own_progress(mode):
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client

    router = make_router()
    httpd, port = serve_background(router, mcp=McpServer(router))
    seen = {"a": [], "b": [], "plain": [], "stops": []}

    def listener(name):
        async def on_progress(progress, total, message):
            seen[name].append((progress, total))
        return on_progress

    async def go():
        transport = streamable_http_client(f"http://127.0.0.1:{port}/mcp",
                                           http_client=httpx2.AsyncClient())
        async with Client(transport, mode=mode) as client:
            wide = {"query": "Alice", "accuracy_hint": "high"}
            results = await asyncio.gather(
                client.call_tool("recall", wide, progress_callback=listener("a")),
                client.call_tool("recall", wide, progress_callback=listener("b")),
                client.call_tool("recall", wide),
                client.call_tool("recall", {"query": "Alice"}, progress_callback=listener("stops")))
            return [r.is_error for r in results]

    try:
        errors = asyncio.run(asyncio.wait_for(go(), 60))
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()
    assert errors == [False] * 4
    assert seen["a"] == [(1.0, 2.0)] and seen["b"] == [(1.0, 2.0)]
    assert seen["plain"] == [] and seen["stops"] == []         # a call that did not widen
