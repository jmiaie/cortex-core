"""Rate limiting of recalls over HTTP (`/recall`, `/recall/stream`, `POST /mcp`):
who is charged, for what, what the caller is told, and what an operator sees.
The limiter's clock is a fake one, so nothing waits."""
import http.client
import json
import socket

import pytest

from cortex import PrometheusTelemetry, Router, TokenAuth
from cortex.adapters.locus import LocusBrain
from cortex.interfaces.mcp_http import count_tool_calls
from cortex.interfaces.mcp_protocol import McpServer
from cortex.adapters.base import Brain, Result
from cortex.limits import LogThrottle, RateLimiter, ServerLimits
from cortex.trust import Trust
from cortex.server import CortexServer, _bound_handler
from cortex.streaming_server import StreamingHandler

import threading

ACME = "acme-token-0123456789abcdef"
GLOBEX = "globex-token-0123456789abcdef"
OPS = "ops-token-0123456789abcdef"
INIT = {"jsonrpc": "2.0", "id": 0, "method": "initialize",
        "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                   "clientInfo": {"name": "t", "version": "1"}}}


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def auth():
    return TokenAuth({"acme": ACME, "globex": GLOBEX, "ops": OPS}, admins=["ops"])


@pytest.fixture
def stack():
    """A server with auth, MCP, streaming and a limiter of 1 recall a second
    with a burst of 2, on a clock the test moves."""
    clock = Clock()
    metrics = PrometheusTelemetry()
    router = Router({"locus": LocusBrain()}, telemetry=metrics)
    handler = _bound_handler(router, metrics, auth(), base=StreamingHandler,
                             mcp=McpServer(router))
    handler.limiter = RateLimiter(1.0, 2, clock=clock)
    handler.limit_log = LogThrottle(10.0, clock=clock)
    httpd = CortexServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02},
                     daemon=True).start()
    yield httpd.server_address[1], clock, metrics, handler
    httpd.shutdown()
    httpd.server_close()
    router.close()


def request(port, method, path, body=None, token=ACME, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    try:
        conn.request(method, path, body=json.dumps(body).encode() if body is not None else None,
                     headers=hdrs)
        resp = conn.getresponse()
        text = resp.read().decode()
        try:
            parsed = json.loads(text) if text else None
        except ValueError:
            parsed = text
        return resp.status, dict(resp.getheaders()), parsed
    finally:
        conn.close()


def recall(port, token=ACME, path="/recall"):
    return request(port, "POST", path, {"query": "Alice"}, token=token)


def rpc(id, method, params=None):
    message = {"jsonrpc": "2.0", "id": id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def tool_call(id=1):
    return rpc(id, "tools/call", {"name": "recall", "arguments": {"query": "Alice"}})


# ── /recall ──────────────────────────────────────────────────────────────


def test_a_caller_over_its_allowance_gets_429_and_a_retry_after(stack):
    port, clock, metrics, _ = stack
    assert [recall(port)[0] for _ in range(2)] == [200, 200]
    status, headers, body = recall(port)
    assert status == 429 and headers["Retry-After"] == "1"
    assert body == {"error": "rate limit exceeded"}
    clock.now += 1.0
    assert recall(port)[0] == 200                         # waiting as told is enough


def test_callers_have_their_own_allowance(stack):
    port, _, _, _ = stack
    for _ in range(3):
        recall(port)
    assert recall(port)[0] == 429
    assert recall(port, token=GLOBEX)[0] == 200


def test_a_refusal_is_counted_by_principal_and_by_status(stack):
    port, _, metrics, _ = stack
    for _ in range(4):
        recall(port)
    text = metrics.render()
    assert 'cortex_rate_limited_total{principal="acme"} 2' in text
    assert 'cortex_http_responses_total{route="/recall",code="429"} 2' in text


def test_only_recalls_are_limited(stack):
    port, _, _, _ = stack
    for _ in range(3):
        recall(port)
    assert request(port, "GET", "/health", token=None)[0] == 200
    assert request(port, "GET", "/tools")[0] == 200
    assert request(port, "GET", "/metrics", token=OPS)[0] == 200


def test_a_refused_token_does_not_spend_anyones_allowance(stack):
    port, _, _, _ = stack
    for _ in range(20):
        assert recall(port, token="not-a-token-0123456789abcdef")[0] == 401
    assert [recall(port)[0] for _ in range(2)] == [200, 200]


def test_a_bad_request_still_costs_the_allowance_it_was_checked_before_its_body(stack):
    port, _, _, _ = stack
    for _ in range(2):
        assert request(port, "POST", "/recall", {"nope": 1})[0] == 400
    assert recall(port)[0] == 429


def test_the_429_reaches_a_client_that_was_mid_upload(stack):
    port, _, _, _ = stack
    for _ in range(2):
        recall(port)
    body = json.dumps({"query": "Alice " + "x" * 50_000}).encode()
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(b"POST /recall HTTP/1.0\r\nContent-Type: application/json\r\n"
                     b"Authorization: Bearer " + ACME.encode() + b"\r\nContent-Length: "
                     + str(len(body)).encode() + b"\r\n\r\n" + body)
        data = b""
        try:
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
        except ConnectionResetError:
            pass
    assert data.startswith(b"HTTP/1.0 429") and b"Retry-After: 1" in data


def test_the_streaming_route_shares_the_allowance(stack):
    port, _, _, _ = stack
    assert recall(port, path="/recall/stream")[0] == 200
    assert recall(port)[0] == 200
    assert recall(port, path="/recall/stream")[0] == 429


def test_refusals_are_logged_once_per_caller_not_once_each(stack, caplog):
    port, clock, _, _ = stack
    with caplog.at_level("WARNING", logger="cortex.server"):
        for _ in range(40):
            recall(port)
        lines = [r for r in caplog.records if "429" in r.getMessage()]
        assert len(lines) == 1
        clock.now += 11                                    # the next interval
        for _ in range(3):
            recall(port)
        lines = [r for r in caplog.records if "429" in r.getMessage()]
        assert len(lines) == 2 and "more refused since the last line" in lines[1].getMessage()


# ── no auth: the address is the key ──────────────────────────────────────


def test_without_auth_the_caller_is_the_address():
    clock = Clock()
    router = Router({"locus": LocusBrain()})
    handler = _bound_handler(router, None, None)
    handler.limiter = RateLimiter(1.0, 2, clock=clock)
    httpd = CortexServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02},
                     daemon=True).start()
    try:
        port = httpd.server_address[1]
        codes = [request(port, "POST", "/recall", {"query": "Alice"}, token=None)[0]
                 for _ in range(3)]
        assert codes == [200, 200, 429]
        # A name in the body is the caller's own claim and does not change the key.
        claimed = request(port, "POST", "/recall", {"query": "Alice", "principal": "someone"},
                          token=None)
        assert claimed[0] == 429
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


# ── POST /mcp ────────────────────────────────────────────────────────────


def mcp(port, body, token=ACME):
    return request(port, "POST", "/mcp", body, token=token,
                   headers={"Accept": "application/json, text/event-stream"})


def test_the_handshake_and_the_listing_are_free(stack):
    port, _, _, _ = stack
    for _ in range(10):
        assert mcp(port, INIT)[0] == 200
        assert mcp(port, {"jsonrpc": "2.0", "method": "notifications/initialized"})[0] == 202
        assert mcp(port, rpc(2, "tools/list"))[0] == 200
        assert mcp(port, rpc(3, "ping"))[0] == 200
    assert mcp(port, tool_call())[0] == 200               # the allowance is untouched


def test_a_tool_call_costs_one_and_the_429_is_a_json_rpc_error(stack):
    port, _, _, _ = stack
    assert [mcp(port, tool_call(i))[0] for i in (1, 2)] == [200, 200]
    status, headers, body = mcp(port, tool_call(3))
    assert status == 429 and headers["Retry-After"] == "1"
    assert body["jsonrpc"] == "2.0" and body["error"]["code"] == -32000
    assert "Rate limit" in body["error"]["message"]


def test_a_batch_pays_for_every_call_in_it_and_is_not_refused_for_ever(stack):
    port, clock, _, _ = stack
    batch = [tool_call(i) for i in range(1, 17)]
    assert mcp(port, batch)[0] == 200                      # served once: it is bigger than the burst
    status, headers, _ = mcp(port, tool_call(99))
    assert status == 429
    wait = int(headers["Retry-After"])
    assert 10 <= wait <= 16                                # the debt: about 14 tokens at 1 a second
    clock.now += wait
    assert mcp(port, tool_call(100))[0] == 200


def test_mcp_and_recall_draw_on_one_allowance(stack):
    port, _, _, _ = stack
    assert recall(port)[0] == 200 and mcp(port, tool_call())[0] == 200
    assert recall(port)[0] == 429


def test_a_huge_batch_is_charged_the_most_a_batch_can_hold_and_leaves_a_small_debt(stack):
    port, clock, _, _ = stack
    # 40 000 tiny calls in one POST: refused (400) because a batch holds at most 16, and the
    # caller is charged for 16, not for 40 000.
    status, _, body = mcp(port, [tool_call(i) for i in range(1, 5000)])
    assert status == 400
    status, headers, _ = mcp(port, tool_call(99))
    assert status == 429 and int(headers["Retry-After"]) <= 16
    clock.now += 16
    assert mcp(port, tool_call(100))[0] == 200


def test_a_tool_call_with_no_id_is_a_notification_and_costs_nothing(stack):
    port, _, _, _ = stack
    note = {"jsonrpc": "2.0", "method": "tools/call",
            "params": {"name": "recall", "arguments": {"query": "Alice"}}}
    for _ in range(10):
        assert mcp(port, note)[0] == 202
    assert mcp(port, tool_call())[0] == 200 and mcp(port, tool_call(2))[0] == 200


def test_counting_the_calls_in_a_payload():
    assert count_tool_calls(tool_call()) == 1
    assert count_tool_calls([tool_call(i) for i in range(40_000)]) == 16
    assert count_tool_calls({"method": "tools/call"}) == 0              # a notification
    assert count_tool_calls([tool_call(1), rpc(2, "ping"), tool_call(3)]) == 2
    assert count_tool_calls(rpc(1, "tools/list")) == 0
    for junk in (None, 5, "x", [], [None, 3], {"method": ["tools/call"]}):
        assert count_tool_calls(junk) == 0


# ── how many a caller may have running ───────────────────────────────────


class Blocking(Brain):
    name, trust, competence = "locus", Trust.INTERNAL, {"factual": 0.9, "ambiguous": 0.9}
    gate = threading.Event()
    entered = threading.Semaphore(0)

    def search(self, query, limit=5):
        Blocking.entered.release()
        Blocking.gate.wait(10)
        return [Result(id="a", text="Alice", score=1.0, origin="docs/a")]


@pytest.fixture
def busy():
    Blocking.gate = threading.Event()
    Blocking.entered = threading.Semaphore(0)
    metrics = PrometheusTelemetry()
    router = Router({"locus": Blocking()}, timeout_s=10)
    handler = _bound_handler(router, metrics, auth(), mcp=McpServer(router),
                             limits=ServerLimits(max_inflight_per_caller=2))
    httpd = CortexServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02},
                     daemon=True).start()
    yield httpd.server_address[1], metrics
    Blocking.gate.set()
    httpd.shutdown()
    httpd.server_close()
    router.close()


def start_calls(port, n, token=ACME):
    results = []
    threads = [threading.Thread(target=lambda: results.append(recall(port, token)[0]))
               for _ in range(n)]
    for t in threads:
        t.start()
    for _ in range(n):
        assert Blocking.entered.acquire(timeout=5)
    return results, threads


def test_a_caller_with_as_many_running_as_allowed_gets_429_and_others_do_not(busy):
    port, metrics = busy
    results, threads = start_calls(port, 2)
    status, headers, body = recall(port)
    assert status == 429 and headers["Retry-After"] == "1"
    assert body == {"error": "too many requests running at once"}
    other, more = start_calls(port, 1, token=GLOBEX)           # another caller is not held back
    Blocking.gate.set()
    for t in threads + more:
        t.join()
    assert results == [200, 200] and other == [200]
    assert 'cortex_concurrency_limited_total{principal="acme"} 1' in metrics.render()


def test_the_place_comes_back_when_a_request_ends_however_it_ends(busy):
    port, _ = busy
    Blocking.gate.set()
    for _ in range(6):                                           # more than the two places
        assert recall(port)[0] == 200
    for _ in range(6):
        assert request(port, "POST", "/recall", {"nope": 1})[0] == 400
    assert recall(port)[0] == 200


def test_a_recall_and_an_mcp_call_draw_on_the_same_places(busy):
    port, _ = busy
    results, threads = start_calls(port, 1)
    mcp_results = []
    t = threading.Thread(target=lambda: mcp_results.append(mcp(port, tool_call())[0]))
    t.start()
    assert Blocking.entered.acquire(timeout=5)
    status, headers, body = mcp(port, tool_call(2))                # the third: refused
    assert status == 429 and body["error"]["code"] == -32000 and headers["Retry-After"] == "1"
    assert mcp(port, INIT)[0] == 200                               # the handshake is not counted
    Blocking.gate.set()
    for thread in threads + [t]:
        thread.join()
    assert results == [200] and mcp_results == [200]


def test_a_body_cut_short_is_not_run_on_what_arrived(busy):
    # The client says 200 bytes, sends a complete JSON document of 18, and goes. What
    # arrived happens to be a valid request; it must not run.
    port, _ = busy
    Blocking.gate.set()
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(b"POST /recall HTTP/1.0\r\nContent-Type: application/json\r\n"
                     b"Authorization: Bearer " + ACME.encode() + b"\r\nContent-Length: 200\r\n\r\n"
                     b'{"query": "Alice"}')
        sock.shutdown(socket.SHUT_WR)
        assert sock.recv(100) == b""               # no answer: the connection just ends
    assert not Blocking.entered.acquire(timeout=0.3)           # the brain was never asked


def test_inflight_counts_and_releases_per_key():
    from cortex.limits import InFlight
    gate = InFlight(2)
    assert gate.acquire("a") and gate.acquire("a") and not gate.acquire("a")
    assert gate.acquire("b") and gate.running("a") == 2
    gate.release("a")
    assert gate.acquire("a") and gate.running("a") == 2
    for _ in range(5):
        gate.release("a")
        gate.release("b")                                       # releasing too often is harmless
    assert gate.running("a") == 0 and gate._running == {}
    for bad in (0, -1, True, 1.5, 10 ** 7):
        with pytest.raises(ValueError):
            InFlight(bad)


# ── configuration ────────────────────────────────────────────────────────


def test_limits_given_to_serve_background_are_applied():
    from cortex.server import serve_background
    router = Router({"locus": LocusBrain()})
    httpd, port = serve_background(router, limits=ServerLimits(rate_limit_per_s=0.001,
                                                                rate_limit_burst=1))
    try:
        assert request(port, "POST", "/recall", {"query": "Alice"}, token=None)[0] == 200
        assert request(port, "POST", "/recall", {"query": "Alice"}, token=None)[0] == 429
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


def test_the_limiters_table_is_visible_in_the_metrics():
    metrics = PrometheusTelemetry()
    router = Router({"locus": LocusBrain()})
    handler = _bound_handler(router, metrics, auth(), limits=ServerLimits(rate_limit_per_s=1))
    handler.limiter.allow(("principal", "acme"))
    text = metrics.render()
    assert "cortex_rate_limit_callers 1\n" in text
    assert "cortex_rate_limit_active_evictions 0\n" in text
    router.close()


def test_no_limits_means_no_limiter():
    router = Router({"locus": LocusBrain()})
    handler = _bound_handler(router, None, None, limits=None)
    assert handler.limiter is None
    assert _bound_handler(router, None, None, limits=ServerLimits()).limiter is None
    router.close()


def test_the_limiter_has_room_for_every_principal_that_has_a_token():
    many = TokenAuth({f"p{i}": f"token-{i:06d}-0123456789abcdef" for i in range(12_000)})
    router = Router({"locus": LocusBrain()})
    handler = _bound_handler(router, None, many, limits=ServerLimits(rate_limit_per_s=5))
    assert handler.limiter.max_keys >= 24_000
    router.close()
