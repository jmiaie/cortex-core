"""POST /mcp on the HTTP server, over real sockets: auth, browser protection,
the transport's status codes, and that the caller's identity comes from the
token and from nothing else."""
import http.client
import json
import socket
import threading

import pytest

from cortex import (InMemoryTelemetry, PrometheusTelemetry, Router, TokenAuth, Trust,
                    principal_allowlist)
from cortex.adapters import KgBrain, LocusBrain, OmpaBrain
from cortex.adapters.base import Brain, Result
from cortex.interfaces.mcp_protocol import McpServer
from cortex.server import serve_background
from cortex.streaming_server import serve_streaming_background

ACME = "acme-token-0123456789abcdef"
GLOBEX = "globex-token-0123456789abcdef"
OPS = "ops-token-0123456789abcdef"
ENV = "io.modelcontextprotocol/"
INIT = {"jsonrpc": "2.0", "id": 0, "method": "initialize",
        "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                   "clientInfo": {"name": "t", "version": "1"}}}


def _auth():
    return TokenAuth({"acme": ACME, "globex": GLOBEX, "ops": OPS}, admins=["ops"])


def post(port, body, token=ACME, headers=None, path="/mcp", raw=None, host=None):
    """-> (status, headers, parsed body | None)"""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    hdrs = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    hdrs.update(headers or {})
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    data = raw if raw is not None else json.dumps(body).encode()
    try:
        conn.request("POST", path, body=data, headers=hdrs, **({"skip_host": True} if host else {}))
        resp = conn.getresponse()
        text = resp.read().decode("utf-8")
        return resp.status, dict(resp.getheaders()), (json.loads(text) if text else None)
    finally:
        conn.close()


def get(port, method="GET", path="/mcp", token=ACME):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, headers={"Authorization": f"Bearer {token}"} if token else {})
        resp = conn.getresponse()
        return resp.status, dict(resp.getheaders()), resp.read()
    finally:
        conn.close()


def raw_exchange(port, request: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(request)
        chunks = []
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
    return b"".join(chunks)


def rpc(id, method, params=None):
    msg = {"jsonrpc": "2.0", "id": id, "method": method}
    if params is not None:
        msg["params"] = params
    return msg


def tool_call(id=1, **arguments):
    return rpc(id, "tools/call", {"name": "recall", "arguments": {"query": "Alice", **arguments}})


class Spy(Brain):
    name, trust, competence = "locus", Trust.INTERNAL, {"factual": 0.9}

    def __init__(self):
        self.calls = []

    def search(self, query, limit=5):
        self.calls.append(query)
        return [Result(id="a", text="Alice runs engineering", score=1.0, origin="docs/a")]


@pytest.fixture(scope="module")
def stack():
    metrics = PrometheusTelemetry()
    router = Router({"locus": LocusBrain(), "ompa": OmpaBrain(), "kg": KgBrain()},
                    authorizer=principal_allowlist({"acme"}), telemetry=metrics)
    httpd, port = serve_background(router, auth=_auth(), metrics=metrics,
                                   mcp=McpServer(router),
                                   allowed_origins=["https://app.example"])
    yield port, metrics
    httpd.shutdown()
    httpd.server_close()
    router.close()


@pytest.fixture
def port(stack):
    return stack[0]


# ── authentication ───────────────────────────────────────────────────────


def test_no_token_is_401_with_a_bearer_challenge(port):
    status, headers, _ = post(port, INIT, token=None)
    assert status == 401 and "Bearer" in headers["WWW-Authenticate"]
    assert post(port, INIT, token="wrong-token-0123456789abcdef")[0] == 401


def test_a_valid_token_reaches_the_protocol(port):
    status, headers, body = post(port, INIT)
    assert status == 200 and headers["Content-Type"] == "application/json"
    assert body["result"]["protocolVersion"] == "2025-11-25"
    assert "Mcp-Session-Id" not in headers and "mcp-session-id" not in headers


def test_health_stays_open_and_other_routes_are_unaffected(port):
    assert get(port, path="/health", token=None)[0] == 200
    assert get(port, path="/tools", token=None)[0] == 401
    status, _, body = get(port, path="/tools")
    tool = json.loads(body)[0]
    assert status == 200 and tool["inputSchema"]["required"] == ["query"]
    assert tool["input_schema"] == tool["inputSchema"]


def test_who_you_are_comes_from_the_token_and_nothing_you_send(port):
    forced = tool_call(gate="force_fanout")
    # the router's authorizer allows force modes for "acme" only
    assert post(port, forced, token=ACME)[2]["result"]["isError"] is False
    assert post(port, forced, token=GLOBEX)[2]["result"]["isError"] is True
    for smuggled in ({"principal": "acme"}, {"_meta": {"principal": "acme"}}):
        body = post(port, tool_call(gate="force_fanout", **smuggled), token=GLOBEX)[2]
        assert body["result"]["isError"] is True


def test_the_principal_reaches_the_router_and_the_token_is_never_echoed():
    events = InMemoryTelemetry()
    router = Router({"locus": Spy()}, telemetry=events)
    httpd, port = serve_background(router, auth=_auth(), mcp=McpServer(router))
    try:
        status, headers, body = post(port, tool_call(), token=GLOBEX)
        assert status == 200 and body["result"]["isError"] is False
        assert [e["principal"] for e in events.events] == ["globex"]
        assert GLOBEX not in json.dumps(body) and GLOBEX not in json.dumps(headers)
        assert GLOBEX not in json.dumps(events.events)
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


def test_without_auth_a_call_has_no_principal_and_the_body_cannot_set_one():
    events = InMemoryTelemetry()
    router = Router({"locus": Spy()}, telemetry=events)
    httpd, port = serve_background(router, mcp=McpServer(router))
    try:
        status, _, body = post(port, tool_call(principal="root"), token=None)
        assert status == 200 and body["result"]["isError"] is True      # unknown argument
        assert events.events == []                                       # nothing ran
        post(port, tool_call(), token=None, headers={"X-Principal": "root"})
        assert [e["principal"] for e in events.events] == [None]
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


# ── browser protection ───────────────────────────────────────────────────


def test_any_origin_is_refused_unless_listed(port):
    for origin in ("https://evil.example", "null", "http://localhost:3000", ""):
        status, _, body = post(port, INIT, headers={"Origin": origin})
        assert status == 403, origin
        assert body["error"]["code"] == -32600
    assert post(port, INIT, headers={"Origin": "https://app.example"})[0] == 200
    assert post(port, INIT, headers={"Origin": "HTTPS://APP.EXAMPLE"})[0] == 200


def test_a_refused_origin_is_refused_before_the_token_is_checked(port):
    status, _, _ = post(port, INIT, token=None, headers={"Origin": "https://evil.example"})
    assert status == 403


def raw_post(port, headers, body, token=ACME):
    """POST /mcp with exactly these header lines (so a name can repeat).
    -> (status, parsed body)"""
    data = json.dumps(body).encode()
    lines = [("Host", f"127.0.0.1:{port}"), ("Content-Type", "application/json"),
             ("Content-Length", str(len(data))), ("Connection", "close")]
    if token:
        lines.append(("Authorization", f"Bearer {token}"))
    head = "".join(f"{k}: {v}\r\n" for k, v in lines + list(headers))
    raw = raw_exchange(port, f"POST /mcp HTTP/1.1\r\n{head}\r\n".encode() + data)
    status = int(raw.split(b" ", 2)[1])
    payload = raw.split(b"\r\n\r\n", 1)[1]
    return status, (json.loads(payload) if payload else None)


def test_two_origin_headers_are_refused_even_if_both_are_listed(port):
    status, body = raw_post(port, [("Origin", "https://app.example"),
                                   ("Origin", "https://app.example")], INIT)
    assert status == 403 and "Origin" in body["error"]["message"]
    assert raw_post(port, [("Origin", "https://app.example")], INIT)[0] == 200


def status_for(address, port, host_header, body=INIT, token=None):
    """POST /mcp to `address` with exactly this Host header. -> status"""
    data = json.dumps(body)
    auth = f"Authorization: Bearer {token}\r\n" if token else ""
    host = f"Host: {host_header}\r\n" if host_header is not None else ""
    request = (f"POST /mcp HTTP/1.1\r\n{host}{auth}Content-Type: application/json\r\n"
               f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n{data}").encode()
    with socket.create_connection((address, port), timeout=5) as sock:
        sock.sendall(request)
        reply = b""
        while chunk := sock.recv(4096):
            reply += chunk
    return int(reply.split(b" ", 2)[1])


def test_with_no_auth_on_loopback_the_host_header_must_be_loopback():
    router = Router({"locus": Spy()})
    httpd, port = serve_background(router, mcp=McpServer(router))
    try:
        for host in (f"127.0.0.1:{port}", f"localhost:{port}", "localhost", f"[::1]:{port}",
                     "LOCALHOST:8765", "127.0.0.2", "[::1]"):
            assert status_for("127.0.0.1", port, host) == 200, host
        for host in ("rebind.attacker.example", f"rebind.attacker.example:{port}",
                     "127.0.0.1.attacker.example", "localhost.", "localhost.evil.com",
                     "localhost:80@evil.com", "localhost:evil.com", "[::1]evil.com",
                     "localhost, evil.com", "", "a b", "[::1", "localhost:99999x", None):
            assert status_for("127.0.0.1", port, host) == 403, host
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


def test_any_loopback_bind_address_gets_the_host_check_not_just_three_spellings():
    router = Router({"locus": Spy()})
    httpd, port = serve_background(router, host="127.0.0.2", mcp=McpServer(router))
    try:
        assert status_for("127.0.0.2", port, "evil.example") == 403
        assert status_for("127.0.0.2", port, f"127.0.0.2:{port}") == 200
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


def test_behind_a_proxy_the_public_host_name_is_listed_and_then_enforced():
    router = Router({"locus": Spy()})
    httpd, port = serve_background(router, auth=_auth(), mcp=McpServer(router),
                                   allowed_hosts=["Cortex.Example"])
    try:
        for host, status in (("cortex.example", 200), ("CORTEX.EXAMPLE:443", 200),
                             (f"localhost:{port}", 200), ("other.example", 403),
                             ("cortex.example.evil.com", 403)):
            assert status_for("127.0.0.1", port, host, token=ACME) == status, host
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


def test_with_auth_and_no_hosts_listed_the_token_is_what_decides(port):
    assert status_for("127.0.0.1", port, "anything.example", token=ACME) == 200
    assert status_for("127.0.0.1", port, "anything.example", token=None) == 401


def test_the_servers_own_errors_do_not_echo_the_request_line_or_log_it(port, caplog):
    secret = "SECRET-TOKEN-0123456789abcdef"
    with caplog.at_level("WARNING", logger="cortex.server"):
        reply = raw_exchange(port, f"GET /mcp?access_token={secret} x HTTP/1.1\r\n\r\n".encode())
        odd = raw_exchange(port, b"G\x1b[31mET /mcp HTTP/1.1\r\nHost: x\r\n\r\n")
    assert b"400" in reply.split(b"\r\n", 1)[0]
    assert secret.encode() not in reply and secret not in caplog.text
    assert b"Bad request syntax" in reply                      # the kind of error stays
    assert "\x1b" not in caplog.text                           # no terminal escapes in the log
    assert b"\x1b" not in odd


def test_a_notification_with_an_unsupported_revision_header_is_400_not_202(port):
    note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    status, _, body = post(port, note, headers={"MCP-Protocol-Version": "2099-01-01"})
    assert status == 400 and body["error"]["code"] == -32022 and body["id"] is None
    assert post(port, note, headers={"MCP-Protocol-Version": "2025-11-25"})[0] == 202
    assert post(port, note)[0] == 202


def test_a_huge_number_is_a_tool_error_and_a_400_never_a_dropped_connection(port):
    for value in (10 ** 400, -(10 ** 400)):
        answer = post(port, tool_call(deadline_ms=value))[2]
        assert answer["result"]["isError"] is True, value
        assert "deadline_ms" in answer["result"]["content"][0]["text"]
    huge = b'{"query": "x", "deadline_ms": ' + b"9" * 400 + b"}"
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("POST", "/recall", body=huge,
                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {ACME}"})
        resp = conn.getresponse()
        assert resp.status == 400 and "deadline_ms" in json.loads(resp.read())["error"]
    finally:
        conn.close()


def test_an_integral_float_is_an_integer_limit(port):
    for limit, ok in ((3.0, True), (2.5, False), (0.0, False), (101.0, False), (True, False)):
        result = post(port, tool_call(limit=limit))[2]["result"]
        assert (result["isError"] is False) == ok, limit


# ── methods, media types, framing ────────────────────────────────────────


def test_get_and_delete_are_405_with_an_allow_header(port):
    for method in ("GET", "DELETE"):
        status, headers, _ = get(port, method)
        assert status == 405 and headers["Allow"] == "POST"


def test_the_route_is_absent_when_mcp_is_not_enabled():
    router = Router({"locus": Spy()})
    httpd, port = serve_background(router)
    try:
        assert post(port, INIT, token=None)[0] == 404
        assert get(port, token=None)[0] == 404
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


def test_content_type_and_accept(port):
    assert post(port, INIT, headers={"Content-Type": "text/plain"})[0] == 415
    assert post(port, INIT, headers={"Content-Type": "application/json; charset=utf-8"})[0] == 200
    assert post(port, INIT, headers={"Accept": "text/event-stream"})[0] == 406
    for ok in ("application/json", "*/*", "application/*", "text/html, application/json;q=0.5"):
        assert post(port, INIT, headers={"Accept": ok})[0] == 200, ok


def test_notifications_and_client_responses_are_202_with_no_body(port):
    for message in ({"jsonrpc": "2.0", "method": "notifications/initialized"},
                    {"jsonrpc": "2.0", "id": 5, "result": {}}):
        status, headers, body = post(port, message)
        assert status == 202 and body is None and headers["Content-Length"] == "0"


def test_bad_json_is_a_parse_error_with_status_400(port):
    for raw in (b"not json", b"", b"{", b"\xff\xfe", b"[" * 100000,
                b'{"a": ' + b"9" * 5000 + b"}"):     # an integer too long to convert
        status, _, body = post(port, None, raw=raw)
        assert status == 400, raw[:20]
        assert body["error"]["code"] == -32700 and body["id"] is None


def test_valid_json_that_is_not_json_rpc_is_not_a_parse_error(port):
    # 1e999999999999 is valid JSON (it reads as infinity)
    status, _, body = post(port, None, raw=b'{"a": 1e999999999999}')
    assert status == 400 and body["error"]["code"] == -32600


def test_invalid_json_rpc_is_400_with_invalid_request(port):
    for message in (5, "x", None, {"jsonrpc": "2.0"}, {"jsonrpc": "1.0", "id": 1, "method": "ping"}):
        status, _, body = post(port, message)
        assert status == 400 and body["error"]["code"] == -32600, message


def test_an_oversized_body_is_413(port):
    status, _, body = post(port, None, raw=b'{"x": "' + b"a" * (1 << 20) + b'"}')
    assert status == 413 and body["error"]["code"] == -32600


def test_a_bad_content_length_is_400(port):
    request = (b"POST /mcp HTTP/1.1\r\nHost: x\r\nContent-Length: abc\r\n"
               b"Authorization: Bearer " + ACME.encode() + b"\r\n\r\n{}")
    assert b" 400 " in raw_exchange(port, request).split(b"\r\n", 1)[0]


# ── protocol over HTTP ───────────────────────────────────────────────────


def test_a_whole_handshake_session_one_request_at_a_time(port):
    assert post(port, INIT)[0] == 200
    assert post(port, {"jsonrpc": "2.0", "method": "notifications/initialized"})[0] == 202
    v = {"MCP-Protocol-Version": "2025-11-25"}
    tools = post(port, rpc(1, "tools/list"), headers=v)[2]["result"]["tools"]
    assert tools[0]["outputSchema"]
    result = post(port, tool_call(2), headers=v)[2]["result"]
    assert result["isError"] is False and result["structuredContent"]["results"]


@pytest.mark.parametrize("version, has_output_schema, has_annotations", [
    ("2024-11-05", False, False), ("2025-03-26", False, True),
    ("2025-06-18", True, True), ("2025-11-25", True, True)])
def test_the_version_header_selects_what_the_tool_looks_like(port, version, has_output_schema,
                                                            has_annotations):
    tool = post(port, rpc(1, "tools/list"), headers={"MCP-Protocol-Version": version})[2][
        "result"]["tools"][0]
    assert ("outputSchema" in tool) == has_output_schema
    assert ("annotations" in tool) == has_annotations


def test_a_missing_version_header_is_taken_as_the_default_revision(port):
    tool = post(port, rpc(1, "tools/list"))[2]["result"]["tools"][0]
    assert "annotations" in tool and "outputSchema" not in tool


def test_batches_follow_the_revision(port):
    batch = [rpc(1, "ping"), {"jsonrpc": "2.0", "method": "notifications/initialized"},
             rpc(2, "tools/list")]
    status, _, body = post(port, batch, headers={"MCP-Protocol-Version": "2025-03-26"})
    assert status == 200 and [a["id"] for a in body] == [1, 2]
    status, _, body = post(port, batch, headers={"MCP-Protocol-Version": "2025-06-18"})
    assert status == 400 and body["error"]["code"] == -32600
    status, _, body = post(port, [{"jsonrpc": "2.0", "method": "notifications/initialized"}],
                           headers={"MCP-Protocol-Version": "2025-03-26"})
    assert status == 202


def test_protocol_errors_travel_in_200_for_handshake_revisions(port):
    status, _, body = post(port, rpc(1, "nope"), headers={"MCP-Protocol-Version": "2025-11-25"})
    assert status == 200 and body["error"]["code"] == -32601


def modern_headers(method, name=None, version="2026-07-28"):
    h = {"MCP-Protocol-Version": version, "Mcp-Method": method}
    if name:
        h["Mcp-Name"] = name
    return h


def modern_body(id, method, params=None, version="2026-07-28"):
    return rpc(id, method, {**(params or {}), "_meta": {
        ENV + "protocolVersion": version, ENV + "clientCapabilities": {}}})


def test_the_2026_07_28_revision_over_http(port):
    status, _, body = post(port, modern_body(1, "server/discover"),
                           headers=modern_headers("server/discover"))
    assert status == 200 and body["result"]["supportedVersions"][-1] == "2026-07-28"
    status, _, body = post(port, modern_body(2, "tools/call", {
        "name": "recall", "arguments": {"query": "Alice"}}),
        headers=modern_headers("tools/call", "recall"))
    assert status == 200 and body["result"]["resultType"] == "complete"


def test_2026_07_28_errors_use_the_statuses_that_revision_gives_them(port):
    good = modern_body(1, "tools/list")
    cases = [
        (good, modern_headers("tools/list", version="2026-07-27"), 400, -32020),
        (good, modern_headers("tools/call"), 400, -32020),
        (good, {"MCP-Protocol-Version": "2026-07-28"}, 400, -32020),
        (modern_body(1, "tools/list", version="2099-01-01"),
         modern_headers("tools/list", version="2099-01-01"), 400, -32022),
        (modern_body(1, "nope"), modern_headers("nope"), 404, -32601),
        (rpc(1, "tools/list", {"_meta": {ENV + "protocolVersion": "2026-07-28"}}),
         modern_headers("tools/list"), 400, -32602),
        (modern_body(1, "tools/call", {"name": "recall", "arguments": {"query": "x"}}),
         modern_headers("tools/call", "other"), 400, -32020),
        (rpc(1, "initialize", {"protocolVersion": "2025-11-25"}),
         {"MCP-Protocol-Version": "2026-07-28"}, 400, -32022),
    ]
    for body, headers, status, code in cases:
        got_status, _, got = post(port, body, headers=headers)
        assert (got_status, got["error"]["code"]) == (status, code), (body, headers, got)


def test_a_version_header_naming_no_known_revision_is_400_and_lists_the_known_ones(port):
    status, _, body = post(port, rpc(1, "tools/list"),
                           headers={"MCP-Protocol-Version": "2027-01-01"})
    assert status == 400 and body["error"]["code"] == -32022
    assert body["error"]["data"]["supported"][0] == "2024-11-05"


def test_a_doubled_version_header_is_refused(port):
    status, body = raw_post(port, [("MCP-Protocol-Version", "2025-11-25"),
                                   ("MCP-Protocol-Version", "2025-03-26")], rpc(1, "ping"))
    assert status == 400 and body["error"]["code"] == -32020
    assert "more than once" in body["error"]["message"]
    assert raw_post(port, [("MCP-Protocol-Version", "2025-11-25")], rpc(1, "ping"))[0] == 200


def test_a_doubled_routing_header_on_a_modern_request_is_refused(port):
    status, body = raw_post(
        port, [("MCP-Protocol-Version", "2026-07-28"), ("Mcp-Method", "tools/list"),
               ("Mcp-Method", "tools/list")], modern_body(1, "tools/list"))
    assert status == 400 and body["error"]["code"] == -32020


# ── operations ───────────────────────────────────────────────────────────


def test_requests_are_counted_by_route_and_status(stack):
    port, metrics = stack
    post(port, INIT)
    post(port, INIT, token=None)
    text = metrics.render()
    assert 'route="/mcp"' in text and 'code="200"' in text and 'code="401"' in text


def test_concurrent_requests_each_get_their_own_answer(port):
    results, errors = {}, []

    def worker(i):
        try:
            status, _, body = post(port, tool_call(i, query=f"Alice Acme {i % 3}"),
                                   token=(ACME, GLOBEX)[i % 2])
            results[i] = (status, body["id"], body["result"]["isError"])
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(30)]
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    assert not errors and len(results) == 30
    assert all(v == (200, i, False) for i, v in results.items())


def test_the_streaming_server_serves_mcp_too():
    router = Router({"locus": Spy()})
    httpd, port = serve_streaming_background(router, auth=_auth(), mcp=McpServer(router))
    try:
        status, _, body = post(port, tool_call(1))
        assert status == 200 and body["result"]["isError"] is False
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


def test_an_unexpected_failure_is_a_json_rpc_internal_error_without_detail():
    """A router that raises is answered inside the protocol: HTTP 200 carrying
    JSON-RPC -32603 (which the 2026-07-28 status table leaves at 200), with
    nothing of the exception in it. The 500 net under that is in
    test_mcp_hardening."""
    class Broken(Router):
        def recall(self, *a, **k):
            raise RuntimeError("secret path /srv/tenants/globex.yaml")

    router = Broken({"locus": Spy()})
    httpd, port = serve_background(router, auth=_auth(), mcp=McpServer(router))
    try:
        status, _, body = post(port, INIT)
        assert status == 200
        status, _, body = post(port, tool_call(1))
        assert status == 200
        assert body["error"] == {"code": -32603, "message": "Internal error"}
        assert "secret" not in json.dumps(body)
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


# ── chunked request bodies ──────────────────────────────────────────────────


def chunked_request(path, chunks, *, headers=None, trailer=b"", token=ACME, terminator=b"0\r\n"):
    """A POST whose body is sent in these chunks (a list of bytes or of
    ready-made (size line, data) pairs)."""
    head = [f"POST {path} HTTP/1.1", "Host: 127.0.0.1", "Content-Type: application/json",
            "Transfer-Encoding: chunked", "Connection: close"]
    if token:
        head.append(f"Authorization: Bearer {token}")
    head += [f"{k}: {v}" for k, v in (headers or {}).items()]
    body = b""
    for chunk in chunks:
        size, data = chunk if isinstance(chunk, tuple) else (f"{len(chunk):x}".encode(), chunk)
        body += size + b"\r\n" + data + b"\r\n"
    return ("\r\n".join(head) + "\r\n\r\n").encode() + body + terminator + trailer + b"\r\n"


def status_and_body(port, request, *, half_close=False):
    """-> (status, parsed body). With `half_close` the client says it has
    finished sending, which is what lets the server notice a body that stops
    short (otherwise it waits for the rest, as it should)."""
    if half_close:
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(request)
            sock.shutdown(socket.SHUT_WR)
            raw = b""
            while chunk := sock.recv(4096):
                raw += chunk
    else:
        raw = raw_exchange(port, request)
    head, _, payload = raw.partition(b"\r\n\r\n")
    return int(head.split(b" ", 2)[1]), (json.loads(payload) if payload.strip() else None)


def test_a_chunked_body_is_read_not_taken_for_an_empty_one(port):
    body = json.dumps(INIT).encode()
    for pieces in ([body], [body[:7], body[7:20], body[20:]], [body[:1]] + [body[1:]]):
        status, answer = status_and_body(port, chunked_request("/mcp", pieces))
        assert status == 200 and answer["result"]["protocolVersion"] == "2025-11-25", pieces


def test_chunk_extensions_trailers_and_hex_case_are_accepted(port):
    body = json.dumps(tool_call()).encode()
    big = [(f"{len(body):X};name=value".encode(), body)]                  # upper-case hex, an extension
    status, answer = status_and_body(
        port, chunked_request("/mcp", big, trailer=b"X-Trailer: 1\r\nY: 2\r\n"))
    assert status == 200 and answer["result"]["isError"] is False


def test_the_json_endpoint_reads_chunked_bodies_too(port):
    body = json.dumps({"query": "Alice Acme"}).encode()
    status, answer = status_and_body(port, chunked_request("/recall", [body[:5], body[5:]]))
    assert status == 200 and answer["principal"] == "acme"


@pytest.mark.parametrize("headers", [
    {"Content-Length": "5"},                              # both framings: how requests are smuggled
    {"Transfer-Encoding": "gzip"},                        # a second one, and not plain chunked
])
def test_a_body_framed_two_ways_or_with_another_encoding_is_refused(port, headers):
    request = chunked_request("/mcp", [b"{}"], headers=headers)
    status, answer = status_and_body(port, request)
    assert status == 400 and answer["error"]["code"] == -32600


def test_a_transfer_encoding_other_than_chunked_is_refused(port):
    request = chunked_request("/mcp", [b"{}"]).replace(b"Transfer-Encoding: chunked",
                                                      b"Transfer-Encoding: gzip, chunked")
    assert status_and_body(port, request)[0] == 400


@pytest.mark.parametrize("size_line", [b"zz", b"+5", b"0x5", b"-1", b"", b"5 5", b"x" * 300,
                                      b"123456789"])
def test_a_malformed_chunk_size_is_a_400(port, size_line):
    request = chunked_request("/mcp", [(size_line, b"hello")])
    status, answer = status_and_body(port, request)
    assert status in (400, 413) and "error" in answer, size_line


def test_chunk_data_that_stops_early_or_lacks_its_terminator_is_a_400(port):
    short = chunked_request("/mcp", [(b"20", b"only a few bytes")])          # says 32, sends 16
    assert status_and_body(port, short, half_close=True)[0] == 400
    unterminated = chunked_request("/mcp", [(b"2", b"{}")]).replace(b"{}\r\n", b"{}XX")
    assert status_and_body(port, unterminated, half_close=True)[0] == 400


def test_a_chunked_body_over_the_limit_is_a_413(port):
    from cortex.validation import MAX_BODY_BYTES
    piece = b" " * (MAX_BODY_BYTES // 4)
    request = chunked_request("/mcp", [piece] * 5)
    status, answer = status_and_body(port, request)
    assert status == 413 and answer["error"]["code"] == -32600


def test_too_many_trailers_are_refused(port):
    request = chunked_request("/mcp", [b"{}"], trailer=b"".join(b"T: 1\r\n" for _ in range(40)))
    assert status_and_body(port, request)[0] == 400


def test_an_empty_chunked_body_is_a_parse_error_not_a_hang(port):
    status, answer = status_and_body(port, chunked_request("/mcp", []))
    assert status == 400 and answer["error"]["code"] == -32700


def test_a_chunked_request_is_authenticated_before_it_is_read(port):
    status, _ = status_and_body(port, chunked_request("/mcp", [b"{}"], token=None))
    assert status == 401


# ── HTTP details ────────────────────────────────────────────────────────────


def test_expect_continue_is_answered_once_the_request_is_accepted(port):
    """curl holds a larger body back until told to go on, and goes on anyway
    after a second: a plain request took a second longer than it needed to."""
    body = json.dumps(INIT).encode()
    head = (f"POST /mcp HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            f"Authorization: Bearer {ACME}\r\nExpect: 100-continue\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode()
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(head)                       # headers only: the body waits for the go-ahead
        assert sock.recv(64).startswith(b"HTTP/1.1 100 Continue")
        sock.sendall(body)
        reply = b""
        while chunk := sock.recv(4096):
            reply += chunk
    assert b" 200 " in reply.split(b"\r\n", 1)[0] and b'"protocolVersion"' in reply


def test_an_unauthenticated_request_is_not_invited_to_upload(port):
    head = (b"POST /mcp HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            b"Expect: 100-continue\r\nContent-Length: 50\r\nConnection: close\r\n\r\n")
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(head)
        first = sock.recv(64)
    assert b"100 Continue" not in first and b" 401 " in first.split(b"\r\n", 1)[0]


def test_head_has_no_body(port):
    for path, status in (("/health", 200), ("/mcp", 405), ("/recall", 405)):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("HEAD", path)
            resp = conn.getresponse()
            assert resp.status == status and resp.read() == b"", path
        finally:
            conn.close()


@pytest.mark.parametrize("value", ["+5", "0x5", "1_0", "-1", "5.0", "five", "5 5", "1" * 16])
def test_a_content_length_that_is_not_plain_digits_is_a_400(port, value):
    request = (f"POST /mcp HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {ACME}\r\n"
               f"Content-Length: {value}\r\nConnection: close\r\n\r\n{{}}").encode()
    assert status_and_body(port, request)[0] == 400, value


def test_two_content_length_headers_are_a_400_not_first_wins(port):
    request = (f"POST /mcp HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {ACME}\r\n"
               "Content-Length: 2\r\nContent-Length: 50\r\nConnection: close\r\n\r\n{}").encode()
    assert status_and_body(port, request)[0] == 400
