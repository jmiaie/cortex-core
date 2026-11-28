"""Progress over MCP: one `notifications/progress` when a recall widens past
the first stores, before its result. The router's callback, the protocol core,
stdio, and the HTTP event stream (which starts only with the first event)."""
import http.client
import io
import json
import threading

import pytest

from cortex import GateConfig, Router
from cortex.adapters.base import Brain, Result
from cortex.interfaces import mcp_http
from cortex.interfaces.mcp_http import accepts_event_stream
from cortex.interfaces.mcp_protocol import McpServer, Session, progress_token
from cortex.interfaces.mcp_stdio import _Writer, run
from cortex.router.gate import Gate
from cortex.server import serve_background
from cortex.trust import Trust

INTENTS = ("factual", "relational", "conceptual", "synthesis", "ambiguous")


class Store(Brain):
    trust = Trust.INTERNAL

    def __init__(self, name, origin):
        super().__init__()
        self.name = name
        self.competence = {i: 0.9 for i in INTENTS}
        self._origin = origin
        self.calls = 0

    def search(self, query, limit=5):
        self.calls += 1
        return [Result(id=self._origin, text="Alice runs engineering", score=1.0,
                       origin=self._origin)]


def make_router():
    brains = {"first": Store("first", "docs/a"), "second": Store("second", "docs/b")}
    gate = Gate(GateConfig(cheap_tier=("first",), authoritative={}),
                {n: dict(b.competence) for n, b in brains.items()})
    return Router(brains, gate=gate)


@pytest.fixture
def router():
    r = make_router()
    yield r
    r.close()


def call(id=1, token="tok", widen=True, version_meta=None):
    arguments = {"query": "Alice"}
    if widen:
        arguments["accuracy_hint"] = "high"      # competence 0.9 is under tau_high: asks the rest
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


# ── the router's callback ────────────────────────────────────────────────


def test_the_router_tells_once_when_it_widens_and_not_when_it_stops(router):
    seen = []
    widened = router.recall("Alice", accuracy_hint="high", on_progress=seen.append)
    assert seen == [{"stage": "escalating", "results": 1, "more_stores": 1}]
    assert widened.brains_called == ["first", "second"]
    seen.clear()
    router.gate.config.tau_low = 0.0                  # never widens on its own
    stopped = router.recall("Alice", on_progress=seen.append)
    assert seen == [] and stopped.brains_called == ["first"]


def test_the_callback_runs_before_the_other_stores_are_asked(router):
    calls_at_callback = []
    router.recall("Alice", accuracy_hint="high",
                  on_progress=lambda info: calls_at_callback.append(router.brains["second"].calls))
    assert calls_at_callback == [0]


def test_a_callback_that_raises_changes_nothing(router):
    def boom(info):
        raise RuntimeError("listener broke")

    with_callback = router.recall("Alice", accuracy_hint="high", on_progress=boom)
    without = router.recall("Alice", accuracy_hint="high")
    assert [r.origin for r in with_callback.results] == [r.origin for r in without.results]
    assert with_callback.confidence == without.confidence


# ── the protocol core ────────────────────────────────────────────────────


def test_a_call_with_a_token_gets_one_notification_before_its_result(router):
    server = McpServer(router)
    order = []
    answer = server.handle(call(token="abc"), session=session(server),
                           notify=lambda m: order.append(m))
    order.append(answer)
    note, result = order
    assert note == {"jsonrpc": "2.0", "method": "notifications/progress",
                    "params": {"progressToken": "abc", "progress": 1, "total": 2,
                               "message": "The first stores answered (1 passage); asking 1 more"}}
    assert result["id"] == 1 and "result" in result


@pytest.mark.parametrize("token", ["t", 7, 0, -3, "x" * 128, 2 ** 53 - 1])
def test_the_token_is_echoed_exactly_as_it_came(router, token):
    server = McpServer(router)
    notes = []
    server.handle(call(token=token), session=session(server), notify=notes.append)
    assert len(notes) == 1
    echoed = notes[0]["params"]["progressToken"]
    assert echoed == token and type(echoed) is type(token)


@pytest.mark.parametrize("token", [True, False, 1.5, None, "", "x" * 129, 2 ** 53, -(2 ** 53),
                                   ["a"], {"a": 1}])
def test_an_unusable_token_is_ignored_not_refused(router, token):
    server = McpServer(router)
    notes = []
    request = call(token="placeholder")
    request["params"]["_meta"]["progressToken"] = token
    answer = server.handle(request, session=session(server), notify=notes.append)
    assert notes == [] and "result" in answer
    assert progress_token(request["params"]) is None


def test_a_meta_that_is_not_an_object_is_no_token():
    assert progress_token({"_meta": "x"}) is None and progress_token(None) is None
    assert progress_token({"_meta": {"progressToken": "ok"}}) == "ok"


def test_the_message_is_left_out_for_the_revision_that_had_none(router):
    server = McpServer(router)
    notes = []
    server.handle(call(), session=session(server, "2024-11-05"), notify=notes.append)
    assert notes[0]["params"] == {"progressToken": "tok", "progress": 1, "total": 2}


def test_no_notification_without_a_token_without_widening_or_without_a_transport(router):
    server = McpServer(router)
    notes = []
    s = session(server)
    server.handle(call(token=None), session=s, notify=notes.append)
    router.gate.config.tau_low = 0.0
    server.handle(call(widen=False), session=s, notify=notes.append)
    assert notes == []
    assert "result" in server.handle(call(), session=s)            # no notify given


def test_nothing_is_sent_for_calls_inside_a_batch(router):
    server = McpServer(router)
    s = Session()
    notes = []
    answers = server.handle([call(1), call(2)], session=s, notify=notes.append)
    assert notes == [] and len(answers) == 2


def test_switched_off_the_token_is_ignored(router):
    server = McpServer(router, progress=False)
    notes = []
    answer = server.handle(call(), session=session(server), notify=notes.append)
    assert notes == [] and "result" in answer


def test_the_notification_says_nothing_a_store_wrote_or_is_called(router):
    server = McpServer(router)
    notes = []
    server.handle(call(), session=session(server), notify=notes.append)
    text = json.dumps(notes)
    for secret in ("Alice", "docs/", "first\"", "second", "0.9", "engineering"):
        assert secret not in text


def test_a_router_stand_in_that_does_not_know_the_argument_still_works_without_a_token(router):
    class Narrow:
        def recall(self, query, limit=5, gate="auto", accuracy_hint=None, principal=None,
                   deadline_ms=None):
            return router.recall(query, limit, gate, accuracy_hint, principal, deadline_ms)

    server = McpServer(Narrow())
    assert "result" in server.handle(call(token=None), session=session(server),
                                     notify=lambda m: None)


# ── stdio ────────────────────────────────────────────────────────────────


def stdio(router, lines, **kwargs):
    out = io.BytesIO()
    run(McpServer(router, **kwargs), io.BytesIO(b"".join(json.dumps(m).encode() + b"\n"
                                                         for m in lines)), out, workers=1)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_over_stdio_the_progress_line_comes_before_the_result(router):
    messages = stdio(router, [INIT, call(id=5, token=5)])
    kinds = [m.get("method") or ("result", m.get("id")) for m in messages]
    assert kinds == [("result", 0), "notifications/progress", ("result", 5)]
    assert messages[1]["params"]["progressToken"] == 5


def test_over_stdio_switched_off_there_is_no_progress_line(router):
    messages = stdio(router, [INIT, call(id=5, token=5)], progress=False)
    assert [m.get("method") for m in messages] == [None, None]


def test_a_progress_line_is_dropped_rather_than_wait_behind_another_write():
    writer = _Writer(io.BytesIO())
    assert writer.send_nowait({"a": 1}) is True
    writer._lock.acquire()
    try:
        done = []
        t = threading.Thread(target=lambda: done.append(writer.send_nowait({"b": 2})))
        t.start()
        t.join(5)
        assert done == [False]                         # did not wait for the lock
    finally:
        writer._lock.release()
    assert writer._stream.getvalue() == b'{"a":1}\n'


def test_a_broken_stream_takes_no_progress():
    class Broken(io.BytesIO):
        def write(self, data):
            raise OSError("gone")

    writer = _Writer(Broken())
    assert writer.send_nowait({"a": 1}) is False and writer.broken
    assert writer.send_nowait({"a": 1}) is False


# ── HTTP ─────────────────────────────────────────────────────────────────


@pytest.fixture
def served():
    made = []

    def make(router=None, **kwargs):
        router = router or make_router()
        httpd, port = serve_background(router, mcp=McpServer(router, **kwargs))
        made.append((httpd, router))
        return port, router

    yield make
    for httpd, router in made:
        httpd.shutdown()
        httpd.server_close()
        router.close()


def post(port, body, accept="application/json, text/event-stream", version="2025-11-25"):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Content-Type": "application/json", "Accept": accept}
    if version:
        headers["MCP-Protocol-Version"] = version
    try:
        conn.request("POST", "/mcp", body=json.dumps(body).encode(), headers=headers)
        resp = conn.getresponse()
        return resp.status, dict(resp.getheaders()), resp.read().decode()
    finally:
        conn.close()


def events(text):
    out = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        lines = block.split("\n")
        assert lines[0] == "event: message" and lines[1].startswith("data: ") and len(lines) == 2
        out.append(json.loads(lines[1][len("data: "):]))
    return out


def test_a_widening_call_with_a_token_is_answered_as_an_event_stream(served):
    port, _ = served()
    status, headers, text = post(port, call(id=9, token="t9"))
    assert status == 200 and headers["Content-Type"] == "text/event-stream"
    assert headers["Cache-Control"] == "no-cache, no-transform"
    assert headers["X-Accel-Buffering"] == "no" and "Content-Length" not in headers
    note, result = events(text)
    assert note["method"] == "notifications/progress" and note["params"]["progressToken"] == "t9"
    assert result["id"] == 9 and result["result"]["isError"] is False
    assert "id:" not in text and "retry:" not in text            # nothing that invites a resume


@pytest.mark.parametrize("change", ["no token", "accept json", "accept any", "q=0", "no widening",
                                    "switched off", "batch"])
def test_otherwise_the_answer_is_one_json_body_as_before(served, change):
    port, router = served(progress=(change != "switched off"))
    body, accept, version = call(id=3), "application/json, text/event-stream", "2025-11-25"
    if change == "no token":
        body = call(id=3, token=None)
    elif change == "accept json":
        accept = "application/json"
    elif change == "accept any":
        accept = "*/*"
    elif change == "q=0":
        accept = "application/json, text/event-stream;q=0"
    elif change == "no widening":
        router.gate.config.tau_low = 0.0
        body = call(id=3, widen=False)
    elif change == "batch":
        body, version = [call(id=3)], "2025-03-26"
    status, headers, text = post(port, body, accept=accept, version=version)
    assert status == 200 and headers["Content-Type"].startswith("application/json")
    assert headers["Content-Length"] == str(len(text.encode()))
    answer = json.loads(text)
    assert (answer[0] if change == "batch" else answer)["id"] == 3


def test_an_error_found_before_the_tool_runs_is_plain_json_not_a_stream(served):
    port, _ = served()
    bad = call(id=4)
    bad["params"]["name"] = "forget_everything"
    status, headers, text = post(port, bad)
    # (in the handshake revisions a JSON-RPC error travels in a 200; the
    # stateless test below covers the 4xx)
    assert status == 200 and headers["Content-Type"].startswith("application/json")
    assert "Content-Length" in headers and json.loads(text)["error"]["code"] == -32602


def test_a_tool_error_with_a_token_is_plain_json(served):
    port, _ = served()
    bad = call(id=4)
    bad["params"]["arguments"] = {"query": ""}
    status, headers, text = post(port, bad)
    assert status == 200 and headers["Content-Type"].startswith("application/json")
    assert json.loads(text)["result"]["isError"] is True


def test_a_failure_after_the_stream_began_is_an_event_not_a_second_response(served):
    class Fails:
        def recall(self, query, on_progress=None, **kwargs):
            on_progress({"stage": "escalating", "results": 1, "more_stores": 1})
            raise SystemExit("a brain did something terrible")

    port, _ = served()
    httpd, port2 = serve_background(make_router(), mcp=McpServer(Fails()))
    try:
        status, headers, text = post(port2, call(id=11))
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert status == 200 and "HTTP/1.0" not in text and "terrible" not in text
    note, failure = events(text)
    assert note["method"] == "notifications/progress"
    assert failure == {"jsonrpc": "2.0", "id": 11,
                       "error": {"code": -32603, "message": "Internal error"}}


def test_a_client_that_went_away_ends_the_stream_and_the_call_still_finishes(served, monkeypatch):
    port, router = served()
    writes = []

    class Handler:
        timeout = 30
        close_connection = False

        class connection:
            @staticmethod
            def settimeout(value):
                pass

        class wfile:
            @staticmethod
            def write(data):
                writes.append(data)
                raise BrokenPipeError

            @staticmethod
            def flush():
                pass

        def _count(self, code):
            pass

        def send_response(self, code):
            pass

        def send_header(self, name, value):
            pass

        def end_headers(self):
            pass

    stream = mcp_http._EventStream(Handler())
    stream.send({"a": 1})
    assert stream.started and stream.dead and len(writes) == 1
    stream.send({"b": 2})
    stream.finish({"c": 3})
    assert len(writes) == 1                              # nothing more, the answer included


@pytest.mark.parametrize("headers, expected", [
    (["application/json, text/event-stream"], True), (["text/event-stream"], True),
    (["TEXT/Event-Stream; q=0.5"], True), (["application/json", "text/event-stream"], True),
    (["*/*"], False), (["text/*"], False), (["application/json"], False), ([], False),
    (["text/event-stream;q=0"], False), (["text/event-stream; q=nope"], False),
    (["text/event-streamx"], False),
])
def test_accept_must_name_the_event_stream(headers, expected):
    assert accepts_event_stream(headers) is expected


def test_the_stateless_revision_streams_too_and_its_header_errors_stay_json(served):
    port, _ = served()
    meta = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
            "io.modelcontextprotocol/clientInfo": {"name": "t", "version": "1"},
            "progressToken": 21}
    body = call(id=21)
    body["params"]["_meta"] = meta
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST", "/mcp", body=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": "2026-07-28", "Mcp-Method": "tools/call",
            "Mcp-Name": "recall"})
        resp = conn.getresponse()
        text = resp.read().decode()
        assert resp.status == 200 and resp.getheader("Content-Type") == "text/event-stream"
        note, result = events(text)
        assert note["params"]["progressToken"] == 21
        assert result["result"]["resultType"] == "complete"
    finally:
        conn.close()
    status, headers, text = post(port, body, version="2026-07-28")       # no routing headers
    assert status >= 400 and headers["Content-Type"].startswith("application/json")


# ── what the post-build review found ─────────────────────────────────────


def test_a_progress_line_is_dropped_when_the_pipe_is_full_instead_of_stalling_the_call():
    import fcntl
    import os
    read_fd, write_fd = os.pipe()
    try:
        flags = fcntl.fcntl(write_fd, fcntl.F_GETFL)
        fcntl.fcntl(write_fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
        try:
            while True:
                os.write(write_fd, b"x" * 65536)             # fill it to the brim
        except BlockingIOError:
            pass
        fcntl.fcntl(write_fd, fcntl.F_SETFL, flags)           # blocking again, as stdout is
        with os.fdopen(write_fd, "wb", buffering=0, closefd=False) as stream:
            writer = _Writer(stream)
            done = []
            t = threading.Thread(target=lambda: done.append(writer.send_nowait({"a": 1})),
                                 daemon=True)
            t.start()
            t.join(5)
            assert done == [False], "the progress write waited on a full pipe"
            assert not writer.broken
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_a_line_too_long_to_be_written_whole_is_not_sent_as_progress():
    writer = _Writer(io.BytesIO())
    assert writer.send_nowait({"a": "x" * 2000}) is False
    assert writer._stream.getvalue() == b""


def test_a_router_written_before_progress_existed_is_served_with_a_token_too(router):
    class Narrow:
        def recall(self, query, limit=5, gate="auto", accuracy_hint=None, principal=None,
                   deadline_ms=None):
            return router.recall(query, limit, gate, accuracy_hint, principal, deadline_ms)

    server = McpServer(Narrow())
    assert server.progress is False
    notes = []
    answer = server.handle(call(token="t"), session=session(server), notify=notes.append)
    assert "result" in answer and notes == []

    class Wide:
        def recall(self, query, **kwargs):
            return router.recall(query, **kwargs)

    assert McpServer(Wide()).progress is True and McpServer(router).progress is True
