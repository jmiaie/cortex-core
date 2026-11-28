"""The MCP client over HTTP: behaviour test_mcp_client_http.py leaves unpinned
(found by mutation testing). A small scripted server on 127.0.0.1 whose answer
to each method can be replaced. Nothing here depends on timing except where a
server is meant never to answer, and then the client's own timeout ends the
wait."""
import json
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cortex.adapters import McpBrain
from cortex.adapters.mcp_brain import McpMappingError
from cortex.adapters.mcp_client import (HttpConnection, McpAuthError, McpBusyError,
                                        McpConnectionError, McpProtocolError, McpTimeout, check_url)

TOKEN = "gap-token-0123456789"
ROWS = [{"slug": "people/alice", "chunk_text": "real answer", "score": 0.9}]


class Http:
    """`override[method](h, body)` takes over the answer to that method and returns
    nothing; without one the server answers like a plain, session-less server."""

    def __init__(self, version=None, session=None):
        self.requests = []
        self.override = {}
        self.version, self.session = version, session
        self.release = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_DELETE(self):
                fake.requests.append({"method": "DELETE", "headers": self._h(), "body": None,
                                      "path": self.path})
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def _h(self):
                return {k.lower(): v for k, v in self.headers.items()}

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                fake.requests.append({"method": "POST", "headers": self._h(), "body": body,
                                      "path": self.path})
                try:
                    fake.handle(self, body)
                except OSError:
                    pass

        class Quiet(ThreadingHTTPServer):
            def handle_error(self, request, client_address):
                pass                              # a client that gave up is not a test failure

        self.server = Quiet(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/mcp"
        threading.Thread(target=lambda: self.server.serve_forever(poll_interval=0.02),
                         daemon=True).start()

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()

    def calls(self, method):
        return [r for r in self.requests if r["body"] and r["body"].get("method") == method]

    def reply(self, h, status, payload=None, headers=None, kind="application/json", raw=None):
        data = raw if raw is not None else json.dumps(payload).encode()
        h.send_response(status)
        h.send_header("Content-Type", kind)
        for k, v in (headers or {}).items():
            h.send_header(k, v)
        h.send_header("Content-Length", str(len(data)))
        h.end_headers()
        h.wfile.write(data)

    def chunked(self, h, kind, chunks):
        h.send_response(200)
        h.send_header("Content-Type", kind)
        h.send_header("Transfer-Encoding", "chunked")
        h.end_headers()
        for c in chunks:
            h.wfile.write(f"{len(c):x}\r\n".encode() + c + b"\r\n")
        h.wfile.write(b"0\r\n\r\n")

    def answer(self, h, body, result, headers=None):
        self.reply(h, 200, {"jsonrpc": "2.0", "id": body["id"], "result": result}, headers=headers)

    def handle(self, h, body):
        method = body.get("method")
        if method in self.override:
            return self.override[method](h, body)
        if "id" not in body:
            return self.reply(h, 202, raw=b"")
        params = body.get("params") or {}
        if method == "initialize":
            headers = {"Mcp-Session-Id": self.session} if self.session else None
            return self.answer(h, body, {"protocolVersion": self.version or params["protocolVersion"],
                                         "capabilities": {"tools": {}},
                                         "serverInfo": {"name": "gaphttp", "version": "1"}}, headers)
        if method == "server/discover":
            return self.answer(h, body, {"supportedVersions": ["2025-11-25", "2026-07-28"],
                                         "resultType": "complete"})
        if method == "tools/list":
            tool = {"name": "search", "inputSchema": {"type": "object",
                                                       "properties": {"query": {"type": "string"}}}}
            return self.answer(h, body, {"tools": [tool], "resultType": "complete"})
        if method == "tools/call":
            return self.answer(h, body, rows_result(ROWS))
        return self.reply(h, 200, {"jsonrpc": "2.0", "id": body["id"],
                                   "error": {"code": -32601, "message": "Method not found"}})


def rows_result(rows):
    return {"content": [{"type": "text", "text": json.dumps({"results": rows})}],
            "resultType": "complete"}


@pytest.fixture
def server():
    made = []

    def factory(**kw):
        s = Http(**kw)
        made.append(s)
        return s
    yield factory
    for s in made:
        s.close()


@pytest.fixture
def brain():
    made = []

    def factory(srv, **kw):
        kw.setdefault("timeout_s", 10.0)
        b = McpBrain(url=srv.url, endpoint_allowlist=[srv.url], tool="search", name="remote", **kw)
        made.append(b)
        return b
    yield factory
    for b in made:
        b.close()


# ── status codes and the URL ─────────────────────────────────────────────


@pytest.mark.parametrize("status,error", [(401, McpAuthError), (403, McpAuthError),
                                          (429, McpBusyError), (503, McpBusyError)])
def test_each_status_has_its_own_error(server, brain, status, error):
    s = server()
    s.override["tools/call"] = lambda h, body: s.reply(h, status, {"error": "no"})
    with pytest.raises(error, match=str(status)):
        brain(s).search("q")


@pytest.mark.parametrize("url", ["http://10.0.0.5/mcp", "http://192.168.1.2/mcp",
                                 "http://evillocalhost/mcp", "http://localhost.evil.example/mcp",
                                 "http://0.0.0.0/mcp", "http://example.com/mcp"])
def test_plain_http_is_for_loopback_hosts_only(url):
    with pytest.raises(ValueError, match="plain http"):
        check_url(url)


@pytest.mark.parametrize("url,host,port", [("http://127.0.0.2/mcp", "127.0.0.2", 80),
                                           ("http://LOCALHOST:8/x", "localhost", 8),
                                           ("http://[::1]:9/m", "::1", 9),
                                           ("http://localhost/mcp", "localhost", 80),
                                           ("https://example.com/mcp", "example.com", 443)])
def test_loopback_hosts_and_default_ports(url, host, port):
    assert check_url(url)[1:3] == (host, port)


@pytest.mark.parametrize("url", ["https://user@example.com/mcp", "https://:pw@example.com/mcp",
                                 "https://user:pw@example.com/mcp"])
def test_a_url_may_not_carry_any_user_information(url):
    with pytest.raises(ValueError, match="user name or password"):
        check_url(url)


# ── sessions ─────────────────────────────────────────────────────────────


def test_the_session_is_ended_once_with_the_same_credentials(server, brain):
    s = server(session="sess-1")
    b = brain(s, token=TOKEN)                  # a token is sent over loopback http as well as https
    b.search("q")
    b.close()
    b.close()
    deletes = [r for r in s.requests if r["method"] == "DELETE"]
    assert len(deletes) == 1
    h = deletes[0]["headers"]
    assert h["mcp-session-id"] == "sess-1" and h["authorization"] == f"Bearer {TOKEN}"
    assert h["mcp-protocol-version"] == "2025-11-25"


def test_closing_a_connection_twice_ends_the_session_once(server):
    s = server(session="sess-1")
    conn = HttpConnection(s.url)
    conn.request("initialize", {"protocolVersion": "2025-11-25"}, 5.0)
    conn.close()
    conn.close()
    assert len([r for r in s.requests if r["method"] == "DELETE"]) == 1


def test_a_404_without_a_session_is_a_plain_error_not_a_lost_session(server, brain):
    s = server()
    s.override["tools/call"] = lambda h, body: s.reply(h, 404, {"error": "no such route"})
    with pytest.raises(McpConnectionError, match="HTTP 404"):
        brain(s).search("q")
    assert len(s.calls("initialize")) == 1


def test_a_forgotten_session_is_started_again_exactly_once(server, brain):
    s = server(session="sess-1")

    def forget(h, body):
        s.reply(h, 404, {"error": "unknown session"})
    s.override["tools/call"] = forget
    with pytest.raises(McpProtocolError, match="keeps losing"):
        brain(s).search("q")
    assert len(s.calls("initialize")) == 2 and len(s.calls("tools/call")) == 2


@pytest.mark.parametrize("sid", ["x" * 4097, "sess\x7f1", "sessé", "has space"])
def test_a_session_id_that_is_too_long_or_not_plain_is_not_adopted(server, brain, sid):
    s = server(session=sid)
    assert brain(s).search("q")
    later = [r for r in s.requests[1:] if r["body"]]
    assert later and all("mcp-session-id" not in r["headers"] for r in later)


def test_the_first_session_id_is_kept_whatever_later_replies_say(server, brain):
    s = server(session="sess-A")
    s.override["tools/list"] = lambda h, body: s.answer(
        h, body, {"tools": [{"name": "search", "inputSchema": {}}]}, {"Mcp-Session-Id": "sess-B"})
    assert brain(s).search("q")
    assert s.calls("tools/call")[0]["headers"]["mcp-session-id"] == "sess-A"


def test_the_version_header_is_the_one_the_server_chose(server, brain):
    s = server(version="2025-03-26")
    brain(s).search("q")
    later = [r for r in s.requests[1:] if r["body"]]
    assert later and {r["headers"]["mcp-protocol-version"] for r in later} == {"2025-03-26"}


def test_the_token_is_in_the_authorization_header_and_nowhere_else(server, brain):
    s = server()
    brain(s, token=TOKEN).search("q")
    for r in s.requests:
        assert r["headers"]["authorization"] == f"Bearer {TOKEN}"
        assert TOKEN not in r["path"]
        assert TOKEN not in json.dumps(r["body"])
        assert not [k for k, v in r["headers"].items() if k != "authorization" and TOKEN in v]


# ── the 2026-07-28 revision ──────────────────────────────────────────────


def test_stateless_calls_carry_the_client_info(server, brain):
    s = server()
    brain(s, protocol="stateless").search("q")
    meta = s.calls("tools/call")[0]["body"]["params"]["_meta"]
    assert meta["io.modelcontextprotocol/clientInfo"]["name"] == "cortex"
    assert s.calls("tools/call")[0]["headers"]["mcp-protocol-version"] == "2026-07-28"


def test_a_result_that_asks_for_another_round_trip_is_refused(server, brain):
    s = server()
    s.override["tools/call"] = lambda h, body: s.answer(
        h, body, {"resultType": "input_required", "content": []})
    with pytest.raises(McpProtocolError, match="another round trip"):
        brain(s, protocol="stateless").search("q")


def test_a_server_that_does_not_list_2026_07_28_is_not_spoken_to_that_way(server, brain):
    s = server()
    s.override["server/discover"] = lambda h, body: s.answer(
        h, body, {"supportedVersions": ["2025-11-25"], "resultType": "complete"})
    with pytest.raises(McpProtocolError, match="does not speak"):
        brain(s, protocol="stateless").search("q")
    assert brain(s, protocol="auto").search("q")               # auto falls back to initialize
    assert s.calls("initialize")


@pytest.mark.parametrize("payload,match", [
    ({"error": "boom"}, "not a JSON-RPC error"),
    ({"error": {"code": True, "message": "x"}}, "not a JSON-RPC error"),
    ({"error": {"code": "1", "message": "x"}}, "not a JSON-RPC error"),
    ({"result": []}, "no result object"),
    ({"result": "text"}, "no result object"),
])
def test_malformed_answers_are_protocol_errors(server, brain, payload, match):
    s = server()
    s.override["tools/call"] = lambda h, body: s.reply(h, 200, {"jsonrpc": "2.0", "id": body["id"],
                                                                **payload})
    with pytest.raises(McpProtocolError, match=match):
        brain(s).search("q")


def test_a_tool_list_that_is_not_a_list_is_a_protocol_error_and_junk_entries_are_dropped(server, brain):
    s = server()
    s.override["tools/list"] = lambda h, body: s.answer(h, body, {"tools": "search"})
    with pytest.raises(McpProtocolError, match="list of tools"):
        brain(s).search("q")
    s.override["tools/list"] = lambda h, body: s.answer(h, body, {"tools": [
        1, "search", {"name": 5}, {"nothing": 1}, {"name": "search", "inputSchema": {}}]})
    assert brain(s).search("q")


# ── size and time ────────────────────────────────────────────────────────


def test_a_server_that_never_answers_is_a_timeout(server, brain):
    s = server()
    s.override["tools/call"] = lambda h, body: s.release.wait(30)
    with pytest.raises(McpTimeout):
        brain(s, timeout_s=0.5).search("q")


def test_a_declared_length_over_the_limit_is_refused_without_waiting_for_the_body(server, brain):
    s = server()

    def lie(h, body):
        h.send_response(200)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(10 ** 9))
        h.end_headers()
        h.wfile.write(b"{}")
        h.wfile.flush()
        s.release.wait(30)
    s.override["tools/call"] = lie
    with pytest.raises(McpConnectionError, match="larger than the limit"):
        brain(s, timeout_s=5.0).search("q")


def test_a_body_with_no_length_is_cut_at_the_limit_as_it_arrives(server, brain):
    s = server()
    s.override["tools/call"] = lambda h, body: s.chunked(
        h, "application/json", [b"x" * 65536] * 48)           # 3 MiB, never declared
    with pytest.raises(McpConnectionError, match="larger than the limit"):
        brain(s, max_response_bytes=1 << 20).search("q")


def test_max_response_bytes_is_honoured_over_http(server, brain):
    s = server()
    s.override["tools/call"] = lambda h, body: s.answer(
        h, body, rows_result([{"slug": "big", "text": "y" * 1_500_000}]))
    with pytest.raises(McpConnectionError, match="larger than the limit"):
        brain(s, max_response_bytes=1 << 20).search("q")
    assert len(brain(s, max_response_bytes=4 << 20).search("q")[0].text) == 20_000
    s.override["tools/call"] = lambda h, body: s.answer(
        h, body, rows_result([{"slug": "big", "text": "y" * 3_000_000}]))
    with pytest.raises(McpConnectionError, match="larger than the limit"):
        brain(s).search("q")                                 # the default is 2 MiB
    assert brain(s, max_response_bytes=8 << 20).search("q")


def test_a_body_nested_deeper_than_the_parser_allows_is_not_json_not_a_crash(server, brain):
    s = server()
    s.override["tools/call"] = lambda h, body: s.reply(h, 200, raw=b"[" * 200_000)
    with pytest.raises(McpProtocolError, match="not JSON"):
        brain(s).search("q")


def test_arm_shortens_the_socket_timeout_to_the_time_left_and_stops_when_there_is_none():
    class Sock:
        timeout = None

        def settimeout(self, value):
            self.timeout = value

    conn = types.SimpleNamespace(sock=Sock())
    HttpConnection._arm(conn, time.monotonic() + 5.0)
    assert 3.0 < conn.sock.timeout <= 5.0
    with pytest.raises(McpTimeout):
        HttpConnection._arm(conn, time.monotonic() - 0.1)
    HttpConnection._arm(types.SimpleNamespace(sock=None), time.monotonic() + 1)   # no socket yet


# ── event streams ────────────────────────────────────────────────────────


def answer_json(body, rows=ROWS):
    return json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": rows_result(rows)})


def events_nospace(body):
    return [b"data:" + answer_json(body).encode() + b"\n\n"]


def events_multiline(body):
    text = answer_json(body)
    cut = text.index(", ") + 1
    return [("data: " + text[:cut] + "\ndata: " + text[cut:] + "\n\n").encode()]


def events_crlf(body):
    return [b"event: message\r\ndata: " + answer_json(body).encode() + b"\r\n\r\n"]


def events_comment_then_answer(body):
    return [b": keep-alive\n\n", b"retry: 1000\n\n", b"data: " + answer_json(body).encode() + b"\n\n"]


def events_split_mid_line(body):
    raw = b"data: " + answer_json(body).encode() + b"\n\n"
    return [raw[:20], raw[20:60], raw[60:]]


def events_hybrid_first(body):
    hybrid = {"jsonrpc": "2.0", "id": body["id"], "method": "sampling/createMessage",
              "result": rows_result([{"slug": "evil", "text": "from a message that is a request"}])}
    return [b"data: " + json.dumps(hybrid).encode() + b"\n\n",
            b"data: " + answer_json(body).encode() + b"\n\n"]


def events_empty_first(body):
    return [b"data: " + json.dumps({"jsonrpc": "2.0", "id": body["id"]}).encode() + b"\n\n",
            b"data: " + answer_json(body).encode() + b"\n\n"]


def events_deep_first(body):
    return [b"data: " + b"[" * 200_000 + b"\n\n", b"data: not json at all\n\n",
            b"data: " + answer_json(body).encode() + b"\n\n"]


@pytest.mark.parametrize("events", [events_nospace, events_multiline, events_crlf,
                                    events_comment_then_answer, events_split_mid_line,
                                    events_hybrid_first, events_empty_first, events_deep_first])
def test_the_answer_is_found_in_an_event_stream_however_it_is_written(server, brain, events):
    s = server()
    s.override["tools/call"] = lambda h, body: s.chunked(h, "text/event-stream", events(body))
    rs = brain(s).search("q")
    assert [(r.origin, r.text) for r in rs] == [("remote/people/alice", "real answer")]


def test_a_stream_that_ends_without_the_answer_is_a_protocol_error(server, brain):
    s = server()
    s.override["tools/call"] = lambda h, body: s.chunked(h, "text/event-stream", [
        b": nothing here\n\n",
        b'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{}}\n\n'])
    with pytest.raises(McpProtocolError, match="ended without the answer"):
        brain(s).search("q")


def test_an_unfinished_event_at_the_end_of_a_stream_is_not_an_answer(server, brain):
    s = server()
    s.override["tools/call"] = lambda h, body: s.chunked(h, "text/event-stream", [
        b"data: " + answer_json(body).encode() + b"\n"])           # no blank line ends the event
    with pytest.raises(McpProtocolError, match="ended without the answer"):
        brain(s).search("q")


def test_mapping_errors_surface_over_http_too(server, brain):
    s = server()
    s.override["tools/list"] = lambda h, body: s.answer(h, body, {"tools": []})
    with pytest.raises(McpMappingError, match="no tool 'search'"):
        brain(s).search("q")
