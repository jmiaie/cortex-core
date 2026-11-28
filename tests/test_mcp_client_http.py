"""The MCP client over HTTP, against an in-process scripted server."""
import json
import logging
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cortex.adapters import McpBrain
from cortex.adapters.mcp_client import (HttpConnection, McpAuthError, McpBusyError,
                                        McpClientError, McpConnectionError, McpProtocolError,
                                        McpRemoteError, McpTimeout, check_url)

ROWS = [{"slug": "people/alice", "chunk_text": "Alice runs engineering.", "score": 0.9}]
TOKEN = "s3cret-token-value"


class Fake:
    """A scripted MCP-over-HTTP server on 127.0.0.1. `opts` picks behaviours."""

    def __init__(self, **opts):
        self.opts = opts
        self.requests: list[dict] = []
        self.sessions = 0
        self.expired = False
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_DELETE(self):
                fake.requests.append({"method": "DELETE", "headers": self._headers(), "body": None})
                if fake.opts.get("delete_trickle"):
                    fake.dribble(self, b"HTTP/1.1 204 No Content\r\nX-Pad: " + b"a" * 200)
                    return
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def _headers(self):
                return {k.lower(): v for k, v in self.headers.items()}

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                body = json.loads(raw)
                headers = self._headers()
                fake.requests.append({"method": "POST", "headers": headers, "body": body})
                try:
                    fake.handle(self, body, headers)
                except OSError:
                    pass                        # the client went away: that is what it was for

        class Quiet(ThreadingHTTPServer):
            def handle_error(self, request, client_address):
                pass                              # a client that gave up is not a test failure

        self.server = Quiet(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/mcp"
        threading.Thread(target=lambda: self.server.serve_forever(poll_interval=0.02),
                         daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    # ── behaviour ────────────────────────────────────────────────────────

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

    def result(self, body):
        method, params = body.get("method"), body.get("params") or {}
        if method == "initialize":
            return {"protocolVersion": params["protocolVersion"], "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fakehttp", "version": "1"}}
        if method == "server/discover":
            return {"supportedVersions": ["2025-11-25", "2026-07-28"], "resultType": "complete",
                    "capabilities": {"tools": {}}}
        if method == "tools/list":
            prop = {"type": "string"}
            if self.opts.get("param"):
                prop["x-mcp-header"] = "Query"
            if self.opts.get("param_bad"):
                prop = {"type": "number", "x-mcp-header": "Query"}
            tool = {"name": "search", "inputSchema": {"type": "object",
                                                       "properties": {"query": prop}}}
            result = {"tools": [tool], "resultType": "complete"}
            if self.opts.get("ttl0"):
                result["ttlMs"] = 0
            return result
        if method == "tools/call":
            return {"content": [{"type": "text", "text": json.dumps({"results": ROWS})}],
                    "resultType": "complete"}
        return None

    def handle(self, h, body, headers):
        o = self.opts
        if o.get("token") and headers.get("authorization") != f"Bearer {o['token']}":
            return self.reply(h, 401, {"error": f"bad token; you sent {headers.get('authorization')}"})
        if (o.get("header_trickle") and body.get("method") == "tools/call") or (
                o.get("connect_trickle") and body.get("method") == "initialize"):
            return self.dribble(h, b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nX-Pad: "
                                + b"a" * 300)
        if o.get("stall_body") and body.get("method") == "tools/call":
            h.send_response(200)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", "100")
            h.end_headers()
            h.wfile.write(b" " * 10)
            h.wfile.flush()
            time.sleep(5)
            return
        if o.get("slow_answers") and "method" not in body and "id" in body:
            time.sleep(0.5)                              # a reply to a request the server sent
            return self.reply(h, 202, raw=b"")
        if o.get("notif_status") and "id" not in body:
            h.send_response(o["notif_status"])
            h.send_header("Content-Length", "0")
            h.end_headers()
            return
        if o.get("redirect") and body.get("method") == "initialize":
            h.send_response(302)
            h.send_header("Location", o["redirect"])
            h.send_header("Content-Length", "0")
            h.end_headers()
            return
        if o.get("status") and body.get("method") == "tools/call":
            return self.reply(h, o["status"], {"error": "nope"})
        if "id" not in body:
            return self.reply(h, 202, raw=b"")
        method = body["method"]
        extra = {}
        if o.get("long_session") and method == "initialize":
            extra["Mcp-Session-Id"] = "s" * 300
        if o.get("bad_session") and method == "initialize":
            extra["Mcp-Session-Id"] = "has a space"
        if o.get("session") and method == "initialize":
            self.sessions += 1
            extra["Mcp-Session-Id"] = f"sess-{self.sessions}"
        elif o.get("session"):
            if headers.get("mcp-session-id") != f"sess-{self.sessions}":
                return self.reply(h, 400, {"error": "no session"})
            if o.get("expire") and method == "tools/call" and not self.expired:
                self.expired = True
                return self.reply(h, 404, {"error": "unknown session"})
            if o.get("always_expire") and method == "tools/call":
                return self.reply(h, 404, {"error": "unknown session"})
        if o.get("jsonrpc_error") and method == "tools/call":
            return self.reply(h, 400, {"jsonrpc": "2.0", "id": body["id"],
                                       "error": {"code": -32602, "message": "bad\nargs"}})
        if o.get("html") and method == "tools/call":
            return self.reply(h, 200, raw=b"<html>", kind="text/html")
        if o.get("notjson") and method == "tools/call":
            return self.reply(h, 200, raw=b"{nope", kind="application/json")
        if o.get("wrongid") and method == "tools/call":
            return self.reply(h, 200, {"jsonrpc": "2.0", "id": 99999, "result": {}})
        if o.get("accepted") and method == "tools/call":
            return self.reply(h, 202, raw=b"")
        if o.get("big") and method == "tools/call":
            return self.reply(h, 200, raw=b"x" * (3 << 20))
        if o.get("sse_big") and method == "tools/call":
            return self.stream(h, [b": " + b"x" * 5000 + b"\n"] * 2000, body)
        if o.get("sse_trickle") and method == "tools/call":
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.send_header("Transfer-Encoding", "chunked")
            h.end_headers()
            try:
                for _ in range(100):
                    h.wfile.write(b"1\r\ndata-without-a-newline"[:3] + b"x\r\n")
                    h.wfile.flush()
                    time.sleep(0.1)
            except OSError:
                pass
            return
        if o.get("trickle") and method == "tools/call":
            h.send_response(200)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", "100000")
            h.end_headers()
            try:
                for _ in range(100):
                    h.wfile.write(b" ")
                    h.wfile.flush()
                    time.sleep(0.1)
            except OSError:
                pass
            return
        result = self.result(body)
        if result is None:
            return self.reply(h, 200, {"jsonrpc": "2.0", "id": body["id"],
                                       "error": {"code": -32601, "message": "Method not found"}})
        answer = {"jsonrpc": "2.0", "id": body["id"], "result": result}
        if o.get("sse_requests") and method == "tools/call":
            events = [b'data: {"jsonrpc":"2.0","id":"r%d","method":"ping"}\n\n' % i
                      for i in range(50)]
            events.append(b"data: " + json.dumps(answer).encode() + b"\n\n")
            return self.stream(h, events, body)
        if o.get("sse_bom_cr") and method == "tools/call":
            payload = b"\xef\xbb\xbfid: 1\rdata: " + json.dumps(answer).encode() + b"\r\r"
            return self.stream(h, [payload[:20], payload[20:]], body)
        if o.get("sse_big_event") and method == "tools/call":
            chunks = [b"data: " + b"x" * 8000 + b"\n"] * 200 + [b"\n"]
            return self.stream(h, chunks, body)
        if o.get("sse") and method == "tools/call":
            events = [
                b'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{}}\n\n',
                b'data: {"jsonrpc":"2.0","id":"srv-1","method":"sampling/createMessage"}\n\n',
                b'data: {"jsonrpc":"2.0","id":"srv-2","method":"ping"}\n\n',
                b"id: 7\nevent: message\ndata: " + json.dumps(answer).encode() + b"\n\n",
            ]
            return self.stream(h, events, body)
        return self.reply(h, 200, answer, headers=extra)

    def dribble(self, h, data):
        """Send `data` one byte at a time, 0.1 s apart: a server that never finishes."""
        try:
            for i in range(len(data)):
                h.wfile.write(data[i:i + 1])
                h.wfile.flush()
                time.sleep(0.1)
        except OSError:
            pass

    def stream(self, h, chunks, body):
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.send_header("Transfer-Encoding", "chunked")
        h.end_headers()
        try:
            for c in chunks:
                h.wfile.write(f"{len(c):x}\r\n".encode() + c + b"\r\n")
            h.wfile.write(b"0\r\n\r\n")
        except OSError:
            pass


@pytest.fixture
def fake():
    made = []

    def make(**opts):
        f = Fake(**opts)
        made.append(f)
        return f
    yield make
    for f in made:
        f.close()


@pytest.fixture
def brain(fake):
    made = []

    def make(server=None, **opts):
        token = opts.pop("token", None)
        if not isinstance(server, Fake):
            server = fake(**({"token": token} if token else {}), **(server or {}))
        kw = {"timeout_s": 10.0, "name": "remote", "tool": "search"}
        kw.update(opts)
        b = McpBrain(url=server.url, endpoint_allowlist=[server.url], token=token, **kw)
        made.append(b)
        return b, server
    yield make
    for b in made:
        b.close()


# ── the conversation ─────────────────────────────────────────────────────


def test_a_search_over_http(brain):
    b, server = brain()
    rs = b.search("alice")
    assert [r.origin for r in rs] == ["remote/people/alice"] and rs[0].score == 0.9
    first = server.requests[0]
    assert first["headers"]["content-type"] == "application/json"
    assert "text/event-stream" in first["headers"]["accept"]
    assert "authorization" not in first["headers"]
    assert "mcp-protocol-version" not in first["headers"]          # not known until initialize
    later = [r for r in server.requests[1:] if r["body"]]
    assert later and all(r["headers"]["mcp-protocol-version"] == "2025-11-25" for r in later)
    assert [r["body"].get("method") for r in later] == [
        "notifications/initialized", "tools/list", "tools/call"]


def test_each_request_has_its_own_increasing_id(brain):
    b, server = brain()
    b.search("one")
    b.search("two")
    ids = [r["body"]["id"] for r in server.requests if r["body"] and "id" in r["body"]]
    assert ids == sorted(set(ids))


def test_a_bearer_token_is_sent_and_never_shown(brain, caplog):
    caplog.set_level(logging.DEBUG)
    b, server = brain(token=TOKEN)
    assert b.search("alice")
    assert all(r["headers"]["authorization"] == f"Bearer {TOKEN}" for r in server.requests)
    assert TOKEN not in caplog.text


def test_a_wrong_token_is_an_auth_error_that_does_not_echo_anything(brain, fake, caplog):
    caplog.set_level(logging.DEBUG)
    server = fake(token="the-right-one")
    b = McpBrain(url=server.url, endpoint_allowlist=[server.url], token=TOKEN, tool="search",
                 name="remote", timeout_s=5)
    try:
        with pytest.raises(McpAuthError) as e:
            b.search("alice")
        assert "401" in str(e.value) and TOKEN not in str(e.value) and "right" not in str(e.value)
        assert TOKEN not in caplog.text
    finally:
        b.close()


def test_a_session_id_is_kept_and_sent_and_ended_on_close(brain):
    b, server = brain(server={"session": True})
    b.search("alice")
    b.search("again")
    sent = [r["headers"].get("mcp-session-id") for r in server.requests if r["method"] == "POST"]
    assert sent[0] is None and set(sent[1:]) == {"sess-1"}
    b.close()
    assert server.requests[-1]["method"] == "DELETE"
    assert server.requests[-1]["headers"]["mcp-session-id"] == "sess-1"


def test_a_session_the_server_forgot_is_started_again_once(brain):
    b, server = brain(server={"session": True, "expire": True})
    assert b.search("alice")
    assert len(server.calls("initialize")) == 2


def test_a_server_that_keeps_forgetting_is_an_error(brain):
    b, server = brain(server={"session": True, "always_expire": True})
    with pytest.raises(McpProtocolError, match="keeps losing"):
        b.search("alice")


def test_stateless_mode_over_http_sends_the_envelope_and_the_routing_headers(brain):
    b, server = brain(protocol="stateless")
    assert b.search("alice")
    call = server.calls("tools/call")[0]
    assert call["headers"]["mcp-protocol-version"] == "2026-07-28"
    assert call["headers"]["mcp-method"] == "tools/call"
    assert call["headers"]["mcp-name"] == "search"
    meta = call["body"]["params"]["_meta"]
    assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert not server.calls("initialize")


# ── event streams ────────────────────────────────────────────────────────


def test_an_event_stream_answer_is_read_and_server_requests_in_it_are_refused(brain):
    b, server = brain(server={"sse": True})
    assert b.search("alice")
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and len([r for r in server.requests
                                                if r["body"] and r["body"].get("id") in
                                                ("srv-1", "srv-2")]) < 2:
        time.sleep(0.02)
    answers = {r["body"]["id"]: r["body"] for r in server.requests
               if r["body"] and r["body"].get("id") in ("srv-1", "srv-2")}
    assert answers["srv-1"]["error"]["code"] == -32601 and answers["srv-2"]["result"] == {}


def test_an_event_stream_that_never_ends_the_call_is_cut_at_the_size_limit(brain):
    b, _ = brain(server={"sse_big": True}, max_response_bytes=1 << 20)
    with pytest.raises(McpConnectionError, match="larger than the limit"):
        b.search("alice")


# ── what is refused ──────────────────────────────────────────────────────


def test_a_redirect_is_never_followed(brain, fake):
    elsewhere = fake()
    b, server = brain(server={"redirect": elsewhere.url})
    with pytest.raises(McpConnectionError, match="redirect"):
        b.search("alice")
    assert elsewhere.requests == []


def test_a_busy_server_is_a_busy_error(brain):
    b, _ = brain(server={"status": 503})
    with pytest.raises(McpBusyError, match="503"):
        b.search("alice")


def test_an_error_status_with_a_json_rpc_error_keeps_its_code(brain):
    b, _ = brain(server={"jsonrpc_error": True})
    with pytest.raises(McpRemoteError) as e:
        b.search("alice")
    assert e.value.code == -32602 and "\n" not in e.value.remote_message


def test_an_error_status_without_one_is_a_plain_connection_error(brain):
    b, _ = brain(server={"status": 500})
    with pytest.raises(McpConnectionError, match="HTTP 500"):
        b.search("alice")


@pytest.mark.parametrize("opt,match", [
    ({"html": True}, "neither JSON nor an event stream"),
    ({"notjson": True}, "not JSON"),
    ({"wrongid": True}, "does not match"),
    ({"accepted": True}, "no answer"),
])
def test_answers_that_are_not_the_answer(brain, opt, match):
    b, _ = brain(server=opt)
    with pytest.raises(McpProtocolError, match=match):
        b.search("alice")


def test_an_answer_over_the_size_limit_is_refused_before_it_is_read(brain):
    b, _ = brain(server={"big": True}, max_response_bytes=1 << 20)
    with pytest.raises(McpConnectionError, match="larger than the limit"):
        b.search("alice")


def test_a_slow_trickle_is_cut_at_the_call_deadline_not_per_read(brain):
    b, _ = brain(server={"trickle": True}, timeout_s=1.0)
    b._client.tools()                       # connect and list; the trickle is in the call
    t0 = time.monotonic()
    with pytest.raises((McpTimeout, McpConnectionError)):
        b.search("alice")
    assert time.monotonic() - t0 < 3


def test_a_stream_that_trickles_without_ever_finishing_a_line_is_cut_at_the_deadline(brain):
    b, _ = brain(server={"sse_trickle": True}, timeout_s=1.0)
    b._client.tools()
    t0 = time.monotonic()
    with pytest.raises((McpTimeout, McpConnectionError)):
        b.search("alice")
    assert time.monotonic() - t0 < 3


def test_nothing_listening_is_a_connection_error(fake):
    server = fake()
    url = server.url
    server.close()
    b = McpBrain(url=url, endpoint_allowlist=[url], tool="search", name="remote", timeout_s=3)
    try:
        with pytest.raises(McpConnectionError, match="could not reach"):
            b.search("alice")
    finally:
        b.close()


def test_urls_are_checked():
    assert check_url("https://example.com/mcp?x=1") == ("https", "example.com", 443, "/mcp?x=1")
    assert check_url("http://localhost:8080")[:3] == ("http", "localhost", 8080)
    assert check_url("http://[::1]:9/m")[1] == "::1"
    for bad, why in [("http://example.com/mcp", "plain http"), ("ftp://x/y", "http://"),
                     ("https://user:pw@example.com/", "user name"), ("https://", "no host"),
                     ("https://example.com/#frag", "fragment"), ("https://example.com:99999/", "URL"),
                     ("http://127.0.0.1.evil.com/", "plain http")]:
        with pytest.raises(ValueError, match=why):
            check_url(bad)


def test_the_url_must_be_under_an_allowlist_entry():
    with pytest.raises(ValueError, match="not allowlisted"):
        McpBrain(url="https://a.example/mcp", tool="t")
    with pytest.raises(ValueError, match="not allowlisted"):
        McpBrain(url="https://a.example/mcp", tool="t", endpoint_allowlist=["https://b.example/"])
    with pytest.raises(ValueError, match="not allowlisted"):
        # a prefix of the host name is not the host
        McpBrain(url="https://a.example.evil.com/mcp", tool="t",
                 endpoint_allowlist=["https://a.example"])
    assert McpBrain(url="https://a.example/mcp", tool="t", endpoint_allowlist=["https://a.example"])


def test_tls_is_verified():
    conn = HttpConnection("https://example.com/mcp", token="x")
    ctx = conn._context
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname is True


def test_a_https_url_to_a_plain_server_fails_cleanly(fake):
    server = fake()
    url = server.url.replace("http://", "https://")
    b = McpBrain(url=url, endpoint_allowlist=[url], tool="search", name="remote", timeout_s=3)
    try:
        with pytest.raises(McpClientError):
            b.search("alice")
    finally:
        b.close()


# ── hard deadlines and the edges of the transport ────────────────────────


def test_a_server_that_trickles_its_headers_is_cut_at_the_deadline(brain):
    b, _ = brain(server={"header_trickle": True}, timeout_s=1.0)
    b._client.tools()                                    # connect first: the trickle is in the call
    t0 = time.monotonic()
    with pytest.raises(McpTimeout):
        b.search("alice")
    assert time.monotonic() - t0 < 3


def test_a_trickled_handshake_ends_at_the_connect_time_and_is_a_failure(brain):
    b, _ = brain(server={"connect_trickle": True}, timeout_s=1.0, connect_timeout_s=2.0)
    t0 = time.monotonic()
    with pytest.raises(McpTimeout):
        b.search("alice")                               # the connecting call, counted
    assert time.monotonic() - t0 < 4.5
    assert b.status()["consecutive_failures"] == 1


def test_a_body_that_stalls_after_its_headers_is_a_timeout_not_a_broken_connection(brain):
    b, _ = brain(server={"stall_body": True}, timeout_s=1.0)
    b._client.tools()
    with pytest.raises(McpTimeout):
        b.search("alice")


def test_server_requests_in_a_stream_are_answered_within_the_calls_time(brain):
    b, _ = brain(server={"sse_requests": True, "slow_answers": True}, timeout_s=1.5)
    t0 = time.monotonic()
    try:
        b.search("alice")
    except McpClientError:
        pass
    assert time.monotonic() - t0 < 3.5                  # 50 slow replies would be 25 s


def test_closing_is_bounded_when_the_servers_reply_to_the_delete_never_ends(brain):
    b, _ = brain(server={"session": True, "delete_trickle": True})
    b.search("alice")
    t0 = time.monotonic()
    b.close()
    assert time.monotonic() - t0 < 4


@pytest.mark.parametrize("status", [200, 204, 201])
def test_any_success_answers_a_notification(brain, status):
    b, _ = brain(server={"notif_status": status})
    assert b.search("alice")


def test_a_long_session_id_is_kept_and_one_with_a_space_is_not(brain):
    b, server = brain(server={"long_session": True})
    b.search("alice")
    assert server.requests[-1]["headers"]["mcp-session-id"] == "s" * 300
    b, server = brain(server={"bad_session": True})
    b.search("alice")
    assert "mcp-session-id" not in server.requests[-1]["headers"]


def test_a_stream_with_a_byte_order_mark_and_bare_carriage_returns_is_read(brain):
    b, _ = brain(server={"sse_bom_cr": True})
    assert b.search("alice")


def test_one_event_over_the_size_limit_is_refused_though_the_stream_is_not(brain):
    b, _ = brain(server={"sse_big_event": True}, max_response_bytes=1 << 20)
    with pytest.raises(McpConnectionError, match="larger than the limit"):
        b.search("alice")


def test_a_content_length_that_is_not_ascii_digits_is_not_a_crash():
    class Stub:
        length = None

        def getheader(self, name):
            return "²"                              # a superscript two: isdigit() but not int()

        def read1(self, n):
            return b""

    conn = HttpConnection("http://127.0.0.1:9/mcp")
    assert conn._read_body(type("C", (), {"sock": None})(), Stub(), time.monotonic() + 5) == b""


def test_stateless_http_mirrors_x_mcp_header_arguments_into_headers(brain):
    b, server = brain(server={"param": True}, protocol="stateless")
    assert b.search("café menu")
    call = server.calls("tools/call")[0]
    assert call["headers"]["mcp-param-query"] == "=?base64?Y2Fm" + "w6kgbWVudQ==?="
    b, server = brain(server={"param": True}, protocol="stateless")
    assert b.search("plain words")
    assert server.calls("tools/call")[0]["headers"]["mcp-param-query"] == "plain words"


def test_the_handshake_era_sends_no_param_headers(brain):
    b, server = brain(server={"param": True})
    assert b.search("plain words")
    assert not [k for k in server.calls("tools/call")[0]["headers"] if k.startswith("mcp-param")]


def test_a_tool_with_an_invalid_x_mcp_header_annotation_is_not_called(brain):
    b, server = brain(server={"param_bad": True}, protocol="stateless", check_tool=False)
    with pytest.raises(McpProtocolError, match="x-mcp-header"):
        b.search("alice")
    assert not server.calls("tools/call")


def test_the_param_header_encoding_and_rules():
    from cortex.adapters.mcp_client import encode_header_value, mcp_param_headers
    assert encode_header_value("plain") == "plain"
    assert encode_header_value(" edge ").startswith("=?base64?")
    assert encode_header_value("=?base64?abc?=").startswith("=?base64?")     # looks encoded
    assert encode_header_value("line\nbreak").startswith("=?base64?")
    schema = {"type": "object", "properties": {
        "q": {"type": "string", "x-mcp-header": "Q"},
        "n": {"type": "integer", "x-mcp-header": "N"},
        "b": {"type": "boolean", "x-mcp-header": "B"},
        "nested": {"type": "object", "properties": {"r": {"type": "string",
                                                            "x-mcp-header": "Region"}}}}}
    got = mcp_param_headers(schema, {"q": "x", "n": 7, "b": False, "nested": {"r": "eu"}})
    assert got == {"Mcp-Param-Q": "x", "Mcp-Param-N": "7", "Mcp-Param-B": "false",
                   "Mcp-Param-Region": "eu"}
    assert mcp_param_headers(schema, {}) == {}                                # absent: omitted
    for bad in ({"x": {"type": "string", "x-mcp-header": "a b"}},
                {"x": {"type": "number", "x-mcp-header": "N"}},
                {"x": {"type": "string", "x-mcp-header": 3}},
                {"x": {"type": "string", "x-mcp-header": "D"},
                 "y": {"type": "string", "x-mcp-header": "d"}}):
        with pytest.raises(McpProtocolError):
            mcp_param_headers({"properties": bad}, {})


def test_a_server_that_says_do_not_keep_the_tool_list_still_gets_one_read_per_minute(brain):
    b, server = brain(server={"ttl0": True}, protocol="stateless")
    for _ in range(3):
        b.search("alice")
    assert len(server.calls("tools/list")) == 1
