"""Gaps that a mutation review of the deploy-hardening change (limits, a followed
tokens file, the connection cap, rate-limit hooks) found: each test here fails
on a one-line mutant of the source that the five test files of the change
(test_ratelimit, test_token_reload, test_connection_cap, test_server_limits,
test_limits_config) let through.

No test here waits a fixed time for something to happen. The limiter, the log
throttle and the server's connection accounting are driven with fake clocks and
socket pairs; the tests over real sockets wait on events, or poll for a
condition that is already true on the happy path. Where a test must show that
something is still blocked (`Event.wait(0.2)`, a 0.3 s socket timeout) the
wait can only make it pass too easily on a slow machine, never fail it.
"""
import errno
import json
import logging
import os
import socket
import socketserver
import threading
import time
import warnings
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from cortex import PrometheusTelemetry, Router, TenantConfig, TokenAuth
from cortex import auth as auth_module
from cortex.adapters.locus import LocusBrain
from cortex.auth import MAX_FILE_BYTES, new_token, token_digest
from cortex.config import ConfigError, load, parse, problems, summarize
from cortex.limits import (MAX_RETRY_AFTER_S, LogThrottle, RateLimiter, ServerLimits,
                           retry_after_header)
from cortex.server import (CortexHandler, CortexServer, _REFUSED, _bound_handler, _hang_up,
                           _tenant_token_problems, follow_tokens, serve, serve_background)
from cortex.streaming_server import StreamingHandler, serve_streaming, serve_streaming_background

ACME = "acme-token-0123456789abcdef"
GLOBEX = "globex-token-0123456789abcdef"
DEMO = '[brains.locus]\nkind = "demo-locus"\n'


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


def poll(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


# ══════════════════════════════════════════════════════════════════════════
# the rate limiter and its helpers
# ══════════════════════════════════════════════════════════════════════════


def test_a_cost_below_one_is_charged_as_one():
    # cost=0 would be a free request, and a negative cost would refill the bucket.
    limiter = RateLimiter(1.0, 2, clock=Clock())
    assert limiter.allow("a", cost=0)[0] and limiter.allow("a", cost=-3)[0]
    assert not limiter.allow("a")[0]


def test_the_default_burst_is_twice_the_rate_rounded_up():
    assert RateLimiter(2.6).burst == 6          # ceil(5.2); floor would say 5
    assert RateLimiter(3.2).burst == 7
    assert RateLimiter(0.1).burst == 5          # never under 5


def test_the_documented_bounds_are_exact():
    assert RateLimiter(100_000).per_s == 100_000.0
    assert RateLimiter(1, 1_000_000).burst == 1_000_000.0
    assert ServerLimits(max_connections=1_000_000).max_connections == 1_000_000
    for call in (lambda: RateLimiter(100_001), lambda: RateLimiter(1, 1_000_001),
                 lambda: ServerLimits(max_connections=1_000_001)):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("bad", [0, -1, True, 2.5, "3", None])
def test_max_keys_is_validated(bad):
    with pytest.raises(ValueError):
        RateLimiter(1.0, max_keys=bad)


def test_the_default_table_holds_ten_thousand_keys():
    limiter = RateLimiter(1.0, clock=Clock())
    assert limiter.max_keys == 10_000
    for i in range(10_000):
        limiter.allow(i)
    assert len(limiter) == 10_000 and limiter.evicted_active == 0
    limiter.allow("one more")
    assert len(limiter) == 10_000 and limiter.evicted_active == 1


def test_the_wait_and_the_header_are_capped_at_an_hour():
    # Literal 3600, not the constant: a test that imports the cap cannot see it change.
    assert MAX_RETRY_AFTER_S == 3600
    limiter = RateLimiter(0.00001, 1, clock=Clock())
    limiter.allow("a", cost=16)
    ok, wait = limiter.allow("a")
    assert not ok and wait == 3600.0
    assert retry_after_header(10 ** 9) == "3600" and retry_after_header(3601) == "3600"
    assert retry_after_header(3600) == "3600"


def test_the_tolerance_is_a_microsecond_of_refill_and_a_nanotoken():
    # At 1000 a second a microsecond is a thousandth of a token: 0.9995 is served.
    clock = Clock(0.0)
    fast = RateLimiter(1000.0, 1, clock=clock)
    fast.allow("a")
    clock.now = 0.0009995
    assert fast.allow("a")[0]
    clock2 = Clock(0.0)
    fast2 = RateLimiter(1000.0, 1, clock=clock2)
    fast2.allow("a")
    clock2.now = 0.00099                              # 0.99 of a token: not served
    assert not fast2.allow("a")[0]
    # At 1 a second the nanotoken matters: 1.0000005 microseconds short is served,
    # 2 microseconds short is not.
    clock3 = Clock(0.0)
    slow = RateLimiter(1.0, 1, clock=clock3)
    slow.allow("a")
    clock3.now = 1 - 1.0000005e-6
    assert slow.allow("a")[0]
    clock4 = Clock(0.0)
    slow2 = RateLimiter(1.0, 1, clock=clock4)
    slow2.allow("a")
    clock4.now = 1 - 2e-6
    assert not slow2.allow("a")[0]


def test_a_token_exactly_the_slack_short_of_a_whole_one_is_served():
    clock = Clock(0.0)
    limiter = RateLimiter(1.0, 1, clock=clock)
    limiter.allow("a")
    clock.now = 1 - limiter._slack
    assert limiter.allow("a")[0]


def test_a_clock_that_steps_back_does_not_take_tokens_away():
    clock = Clock(100.0)
    limiter = RateLimiter(1.0, 3, clock=clock)
    limiter.allow("a")                                # two left
    clock.now = 50.0
    assert limiter.allow("a")[0] and limiter.allow("a")[0]


def test_allow_holds_the_limiters_lock():
    limiter = RateLimiter(1.0, 5, clock=Clock())
    limiter._lock.acquire()
    done = threading.Event()
    threading.Thread(target=lambda: (limiter.allow("a"), done.set()), daemon=True).start()
    try:
        assert not done.wait(0.2), "allow() ran while the lock was held"
    finally:
        limiter._lock.release()
    assert done.wait(5)


def test_a_bucket_dropped_before_it_had_refilled_is_counted_once_each():
    clock = Clock()
    limiter = RateLimiter(0.001, 1, clock=clock, max_keys=2)
    limiter.allow("a")
    limiter.allow("b")
    clock.now += 5                                    # 0.005 of a token: nowhere near full
    limiter.allow("c")
    assert limiter.evicted_active == 1
    limiter.allow("d")
    assert limiter.evicted_active == 2


def test_the_log_throttle_keeps_the_most_recently_used_keys():
    clock = Clock()
    throttle = LogThrottle(10.0, clock=clock, max_keys=3)
    for key in "abc":
        assert throttle.take(key) == 0
    clock.now += 11
    assert throttle.take("a") == 0                     # a is the most recent again
    throttle.take("d")                                 # drops the least recent: b
    assert set(throttle._state) == {"c", "a", "d"}
    for i in range(100):
        throttle.take(f"k{i}")
    assert set(throttle._state) == {"k97", "k98", "k99"}


def test_the_log_throttle_default_interval_is_ten_seconds():
    assert LogThrottle().interval_s == 10.0


# ══════════════════════════════════════════════════════════════════════════
# the metrics the change added
# ══════════════════════════════════════════════════════════════════════════


def test_a_caller_with_no_principal_is_labelled_anonymous():
    metrics = PrometheusTelemetry()
    metrics.record_rate_limited(None)
    assert 'cortex_rate_limited_total{principal="anonymous"} 1' in metrics.render()


def test_a_gauge_that_raises_is_left_out_of_the_scrape_not_the_scrape():
    metrics = PrometheusTelemetry()
    metrics.add_gauge("good", lambda: 3)
    metrics.add_gauge("bad", lambda: 1 / 0)
    text = metrics.render()
    assert "cortex_good 3" in text and "cortex_bad" not in text
    assert "cortex_recall_latency_ms_count" in text


def test_gauges_are_typed_formatted_and_end_the_page_with_a_newline():
    metrics = PrometheusTelemetry()
    metrics.add_gauge("ratio", lambda: 2.5)
    metrics.add_gauge("size", lambda: 7)
    text = metrics.render()
    assert "# TYPE cortex_ratio gauge\ncortex_ratio 2.5\n" in text      # not truncated to 2
    assert text.endswith("cortex_size 7\n")                              # a scrape ends in a newline


def test_registering_a_gauge_again_replaces_its_reader():
    metrics = PrometheusTelemetry()
    metrics.add_gauge("g", lambda: 1)
    metrics.add_gauge("g", lambda: 2)
    assert "cortex_g 2" in metrics.render() and "cortex_g 1" not in metrics.render()


# ══════════════════════════════════════════════════════════════════════════
# the connection accounting, driven without threads or sockets that matter
# ══════════════════════════════════════════════════════════════════════════


class FakeTime:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)


class Quiet(socketserver.BaseRequestHandler):
    def handle(self):
        pass


@pytest.fixture
def fake_time(monkeypatch):
    fake = FakeTime()
    monkeypatch.setattr("cortex.server.time", fake)
    return fake


@pytest.fixture
def accounting(monkeypatch, fake_time):
    """A capped CortexServer that is never started. The stdlib's thread-per-request
    step is replaced by a list, so a connection is 'in' the server (in `_conns`)
    until `shutdown_request` says it is out, and time is `fake_time`."""
    started = []
    monkeypatch.setattr(socketserver.ThreadingMixIn, "process_request",
                        lambda self, request, client_address: started.append(request))
    made, ends = [], []

    def make(cap=3, **kw):
        httpd = CortexServer(("127.0.0.1", 0), Quiet, max_connections=cap, **kw)
        made.append(httpd)
        return httpd

    def connect():
        server_end, client_end = socket.socketpair()
        server_end.settimeout(10)            # a refusal that wrongly blocks fails, it does not hang
        ends.extend([server_end, client_end])
        return server_end, client_end

    yield SimpleNamespace(make=make, connect=connect, started=started)
    for httpd in made:
        httpd.server_close()
    for s in ends:
        s.close()


ADDR = ("127.0.0.1", 40000)


def eof(client_end):
    client_end.settimeout(5)
    return client_end.recv(4096) == b""


def test_when_full_the_oldest_connection_still_sending_for_long_enough_makes_room(accounting,
                                                                                   fake_time):
    httpd = accounting.make(cap=3)                    # the default minimum age (0.25 s) is under test
    a, a_cli = accounting.connect()
    b, b_cli = accounting.connect()
    c, c_cli = accounting.connect()
    fake_time.now = 0.0
    httpd.process_request(a, ADDR)
    fake_time.now = 0.0625
    httpd.process_request(b, ADDR)
    fake_time.now = 0.125
    httpd.process_request(c, ADDR)
    httpd.reading_done(a)                             # a is being served: never a victim
    # 0.1875: b is 0.125 old and c 0.0625 old, too young; a is being served: the newcomer is refused.
    fake_time.now = 0.1875
    d, d_cli = accounting.connect()
    httpd.process_request(d, ADDR)
    assert d not in accounting.started and httpd.refused == 1 and httpd.evicted == 0
    d_cli.settimeout(5)
    assert d_cli.recv(4096).startswith(b"HTTP/1.0 503")
    # 0.3125: b is exactly the minimum age and goes; c (0.1875) stays.
    fake_time.now = 0.3125
    e, e_cli = accounting.connect()
    httpd.process_request(e, ADDR)
    assert e in accounting.started and httpd.evicted == 1
    assert b not in httpd._conns and c in httpd._conns and a in httpd._conns
    assert eof(b_cli)
    assert httpd.peak_connections == 3 and httpd.open_connections == 3
    # 0.625: c and e are both old enough: the older, c, goes.
    fake_time.now = 0.625
    f, f_cli = accounting.connect()
    httpd.process_request(f, ADDR)
    assert c not in httpd._conns and e in httpd._conns and f in httpd._conns
    assert httpd.evicted == 2 and httpd.peak_connections == 3


def test_a_connection_still_sending_after_twenty_seconds_is_cut_once(accounting, fake_time):
    metrics = PrometheusTelemetry()
    httpd = accounting.make(cap=4, metrics=metrics)   # the default deadline is under test
    a, a_cli = accounting.connect()
    b, b_cli = accounting.connect()
    fake_time.now = 0.0
    httpd.process_request(a, ADDR)
    fake_time.now = 5.0
    httpd.process_request(b, ADDR)
    httpd.reading_done(b)
    for now in (19.9, 20.0):                          # not after exactly the deadline
        fake_time.now = now
        httpd.service_actions()
        assert httpd.cut_for_slowness == 0
    fake_time.now = 20.1
    httpd.service_actions()
    assert httpd.cut_for_slowness == 1 and eof(a_cli)
    assert 'cortex_connection_events_total{event="deadline"} 1' in metrics.render()
    fake_time.now = 100.0
    httpd.service_actions()                           # a is not cut again; b is being served
    assert httpd.cut_for_slowness == 1
    assert 'cortex_connection_events_total{event="deadline"} 1' in metrics.render()


def test_a_refused_connection_is_never_handed_to_a_handler_thread(accounting, fake_time):
    httpd = accounting.make(cap=1)
    a, _ = accounting.connect()
    httpd.process_request(a, ADDR)
    httpd.reading_done(a)
    b, b_cli = accounting.connect()
    httpd.process_request(b, ADDR)
    assert accounting.started == [a] and httpd.refused == 1


def test_reading_done_for_a_connection_the_server_no_longer_holds_is_harmless(accounting):
    httpd = accounting.make(cap=2)
    ghost, _ = accounting.connect()
    httpd.reading_done(ghost)                         # evicted a moment ago, say
    uncapped = accounting.make(cap=0)
    uncapped.reading_done(ghost)
    assert httpd.open_connections == 0


def test_the_slot_is_free_before_the_socket_is_closed(accounting, fake_time):
    seen = []

    class Probe(CortexServer):
        def close_request(self, request):
            seen.append(request in self._conns)
            super().close_request(request)

    httpd = Probe(("127.0.0.1", 0), Quiet, max_connections=2)
    try:
        a, _ = accounting.connect()
        httpd.process_request(a, ADDR)
        assert a in httpd._conns
        httpd.shutdown_request(a)
        assert seen == [False] and httpd.open_connections == 0
    finally:
        httpd.server_close()


@pytest.mark.parametrize("operation", ["shutdown_request", "reading_done", "process_request",
                                       "service_actions"])
def test_every_change_to_the_connection_table_is_made_under_its_lock(accounting, operation):
    httpd = accounting.make(cap=2)
    a, _ = accounting.connect()
    httpd.process_request(a, ADDR)
    b, _ = accounting.connect()
    call = {"shutdown_request": lambda: httpd.shutdown_request(a),
            "reading_done": lambda: httpd.reading_done(a),
            "process_request": lambda: httpd.process_request(b, ADDR),
            "service_actions": lambda: httpd.service_actions()}[operation]
    done = threading.Event()
    httpd._conn_lock.acquire()
    threading.Thread(target=lambda: (call(), done.set()), daemon=True).start()
    try:
        assert not done.wait(0.2), f"{operation} ran while the connection lock was held"
    finally:
        httpd._conn_lock.release()
    assert done.wait(5)


def test_the_open_connections_gauge_reports_the_open_count_and_only_with_a_cap(accounting):
    metrics = PrometheusTelemetry()
    httpd = accounting.make(cap=5, metrics=metrics)
    for _ in range(2):
        httpd.process_request(accounting.connect()[0], ADDR)
    assert "# TYPE cortex_connections_open gauge" in metrics.render()
    assert "cortex_connections_open 2\n" in metrics.render()
    uncapped = PrometheusTelemetry()
    accounting.make(cap=0, metrics=uncapped)
    assert "connections_open" not in uncapped.render()


def test_the_library_default_is_no_cap(accounting):
    httpd = CortexServer(("127.0.0.1", 0), Quiet)
    try:
        assert httpd.max_connections == 0
    finally:
        httpd.server_close()


class Spy:
    """A socket that writes down what is done to it."""
    def __init__(self):
        self.calls = []

    def setblocking(self, flag):
        self.calls.append(("setblocking", flag))

    def send(self, data):
        self.calls.append(("send", data))
        return len(data)

    def recv(self, n):
        self.calls.append(("recv", n))
        return b""

    def shutdown(self, how):
        self.calls.append(("shutdown", how))

    def close(self):
        self.calls.append(("close",))


def test_a_refusal_never_blocks_says_503_drains_what_came_and_closes(accounting):
    httpd = accounting.make(cap=1)
    spy = Spy()
    httpd._refuse_connection(spy, ADDR)
    names = [c[0] for c in spy.calls]
    assert names[0] == "setblocking" and spy.calls[0][1] is False   # before anything that could wait
    assert spy.calls[1] == ("send", _REFUSED)
    assert names[2] == "recv"                                       # what the client sent is drained,
    assert "shutdown" in names and names[-1] == "close"             # then it is closed
    assert names.index("recv") < names.index("shutdown")
    assert _REFUSED.startswith(b"HTTP/1.0 503") and b"Retry-After: 1\r\n" in _REFUSED
    assert httpd.refused == 1


def test_a_silent_client_does_not_stall_the_refusal(accounting):
    httpd = accounting.make(cap=1)
    server_end, client_end = accounting.connect()
    done = threading.Event()
    threading.Thread(target=lambda: (httpd._refuse_connection(server_end, ADDR), done.set()),
                     daemon=True).start()
    assert done.wait(5), "the refusal blocked on a client that had sent nothing"
    client_end.settimeout(5)
    data = b""
    while chunk := client_end.recv(4096):
        data += chunk
    assert data == _REFUSED and server_end.fileno() == -1


def test_hanging_up_on_a_connection_that_is_already_gone_is_harmless():
    gone, other = socket.socketpair()
    gone.close()
    other.close()
    _hang_up(gone)                                    # EBADF: nothing to do, nothing to raise


class Boom:
    """A metrics sink that fails."""
    def record_connection(self, event):
        raise RuntimeError("sink down")

    def record_rate_limited(self, principal):
        raise RuntimeError("sink down")

    def render(self):
        return ""


def test_a_failing_metrics_sink_does_not_break_the_connection_path(accounting):
    httpd = accounting.make(cap=1, metrics=Boom())
    httpd._count_connection("refused", ADDR, "x")
    assert httpd.refused == 1


def test_each_kind_of_connection_event_has_its_own_log_line(accounting, caplog):
    httpd = accounting.make(cap=1)
    with caplog.at_level("WARNING", logger="cortex.server"):
        for _ in range(5):
            httpd._count_connection("refused", ADDR, "no slot")
            httpd._count_connection("evicted", ADDR, "cut")
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("connection ")]
    assert len([x for x in lines if x.startswith("connection refused")]) == 1
    assert len([x for x in lines if x.startswith("connection evicted")]) == 1


def test_the_connection_log_line_says_how_many_are_open_of_how_many(accounting, caplog):
    httpd = accounting.make(cap=5)
    for _ in range(2):
        httpd.process_request(accounting.connect()[0], ADDR)
    with caplog.at_level("WARNING", logger="cortex.server"):
        httpd._count_connection("refused", ADDR, "no slot")
    assert any("(2 open of 5)" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("code", [errno.ECONNABORTED, errno.EBADF, errno.EINTR])
def test_other_accept_errors_do_not_back_off(code, monkeypatch, fake_time):
    httpd = CortexServer(("127.0.0.1", 0), Quiet)
    try:
        monkeypatch.setattr(ThreadingHTTPServer, "get_request",
                            lambda self: (_ for _ in ()).throw(OSError(code, "x")))
        with pytest.raises(OSError):
            httpd.get_request()
        assert fake_time.slept == [] and httpd.accept_errors == 0
    finally:
        httpd.server_close()


def test_the_default_backoff_is_short_but_not_zero_and_the_error_is_metered_and_logged(
        monkeypatch, fake_time, caplog):
    metrics = PrometheusTelemetry()
    httpd = CortexServer(("127.0.0.1", 0), Quiet, max_connections=4, metrics=metrics)
    try:
        monkeypatch.setattr(ThreadingHTTPServer, "get_request",
                            lambda self: (_ for _ in ()).throw(OSError(errno.EMFILE, "no fds")))
        with caplog.at_level("WARNING", logger="cortex.server"):
            with pytest.raises(OSError):
                httpd.get_request()
        assert len(fake_time.slept) == 1 and 0 < fake_time.slept[0] <= 1.0
        assert 'cortex_connection_events_total{event="accept_error"} 1' in metrics.render()
        assert any("accept failed (EMFILE)" in r.getMessage() for r in caplog.records)
    finally:
        httpd.server_close()


# ══════════════════════════════════════════════════════════════════════════
# the handlers, over real sockets
# ══════════════════════════════════════════════════════════════════════════


class SpyBrain(LocusBrain):
    """Counts the recalls that reach it; can be told to wait."""
    def __init__(self):
        self.calls = []
        self.entered = threading.Event()
        self.gate = threading.Event()
        self.gate.set()

    def search(self, query, limit=5):
        self.calls.append(query)
        self.entered.set()
        self.gate.wait(10)
        return super().search(query, limit)


class Probe(CortexHandler):
    """Writes down, for each response, whether the server still thought the
    client was sending its request."""
    seen: list = []

    def _json(self, code, body, headers=None):
        conn = self.server._conns.get(self.request)
        Probe.seen.append((self.command, self.path, code, "untracked" if conn is None
                           else conn.reading))
        super()._json(code, body, headers)


@pytest.fixture
def servers():
    made, routers = [], []

    def make(router=None, *, base=CortexHandler, auth=None, metrics=None, mcp=None,
             limiter=None, limit_log=None, cap=0, **attrs):
        if router is None:
            router = Router({"locus": LocusBrain()})
        routers.append(router)
        handler = _bound_handler(router, metrics, auth, base=base, mcp=mcp)
        if limiter is not None:
            handler.limiter = limiter
            handler.limit_log = limit_log
        kwargs = {"max_connections": cap, "metrics": metrics} if cap else {}
        httpd = CortexServer(("127.0.0.1", 0), handler, **kwargs)
        for name, value in attrs.items():
            setattr(httpd, name, value)
        threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02},
                         daemon=True).start()
        made.append(httpd)
        return httpd, httpd.server_address[1]

    yield make
    for httpd in made:
        httpd.shutdown()
        httpd.server_close()
    for router in routers:
        router.close()


def raw(port, payload, timeout=10):
    """Everything the server sends back until it closes the connection."""
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        sock.sendall(payload)
        data = b""
        while chunk := sock.recv(4096):
            data += chunk
    return data


def post(path, body, extra=b""):
    return (b"POST " + path.encode() + b" HTTP/1.0\r\nContent-Type: application/json\r\n"
            + extra + b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)


def test_the_server_stops_waiting_on_a_client_as_soon_as_the_request_is_in(servers):
    Probe.seen = []
    httpd, port = servers(base=Probe, cap=8)
    raw(port, b"GET /health HTTP/1.0\r\n\r\n")
    raw(port, b"HEAD /health HTTP/1.0\r\n\r\n")
    raw(port, b"DELETE /nothing HTTP/1.0\r\n\r\n")
    raw(port, post("/recall", json.dumps({"query": "Alice"}).encode()))
    raw(port, post("/recall", b"{not json"))                               # 400 after the body
    raw(port, b"POST /recall HTTP/1.0\r\nContent-Length: abc\r\n\r\n")     # 400 before any body
    assert poll(lambda: len(Probe.seen) == 6), Probe.seen
    assert [s[2] for s in Probe.seen] == [200, 200, 404, 200, 400, 400]
    assert [s[3] for s in Probe.seen] == [False] * 6, Probe.seen


def test_a_recall_in_progress_is_not_cut_to_make_room_for_a_newcomer(servers):
    brain = SpyBrain()
    brain.gate.clear()
    httpd, port = servers(Router({"locus": brain}), cap=1, EVICT_MIN_AGE_S=0.0)
    result = []
    client = threading.Thread(target=lambda: result.append(
        raw(port, post("/recall", json.dumps({"query": "Alice"}).encode()))))
    client.start()
    try:
        assert brain.entered.wait(5), "the recall never reached the brain"
        assert raw(port, b"GET /health HTTP/1.0\r\n\r\n").startswith(b"HTTP/1.0 503")
        assert httpd.evicted == 0
    finally:
        brain.gate.set()
        client.join(10)
    assert result and result[0].startswith(b"HTTP/1.0 200")


def fresh_limiter(per_s=1.0, burst=1):
    clock = Clock()
    return RateLimiter(per_s, burst, clock=clock), clock


def test_a_refused_recall_never_reaches_a_brain_and_is_answered_once(servers):
    brain = SpyBrain()
    limiter, _ = fresh_limiter()
    httpd, port = servers(Router({"locus": brain}), limiter=limiter,
                          limit_log=LogThrottle(10.0, clock=Clock()))
    body = json.dumps({"query": "Alice"}).encode()
    assert raw(port, post("/recall", body)).startswith(b"HTTP/1.0 200")
    assert len(brain.calls) == 1
    second = raw(port, post("/recall", body))              # read until the server hangs up
    assert second.startswith(b"HTTP/1.0 429") and second.count(b"HTTP/1.0") == 1
    assert len(brain.calls) == 1


def test_a_refused_mcp_tool_call_never_reaches_a_brain_and_is_answered_once(servers):
    from cortex.interfaces.mcp_protocol import McpServer
    brain = SpyBrain()
    router = Router({"locus": brain})
    limiter, _ = fresh_limiter()
    httpd, port = servers(router, mcp=McpServer(router), limiter=limiter,
                          limit_log=LogThrottle(10.0, clock=Clock()))
    call = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "recall", "arguments": {"query": "Alice"}}}).encode()
    accept = b"Host: localhost\r\nAccept: application/json, text/event-stream\r\n"
    assert raw(port, post("/mcp", call, accept)).startswith(b"HTTP/1.0 200")
    assert len(brain.calls) == 1
    second = raw(port, post("/mcp", call, accept))
    assert second.startswith(b"HTTP/1.0 429") and second.count(b"HTTP/1.0") == 1
    assert len(brain.calls) == 1


def test_the_retry_after_of_a_refused_recall_is_the_wait_not_a_constant(servers):
    limiter, _ = fresh_limiter(0.1, 1)        # a token takes ten seconds
    httpd, port = servers(limiter=limiter, limit_log=LogThrottle(10.0, clock=Clock()))
    body = json.dumps({"query": "Alice"}).encode()
    raw(port, post("/recall", body))
    refused = raw(port, post("/recall", body))
    assert refused.startswith(b"HTTP/1.0 429") and b"Retry-After: 10\r\n" in refused


def test_a_failing_metrics_sink_does_not_turn_a_429_into_a_crash(servers):
    class FailingSink(PrometheusTelemetry):
        def record_rate_limited(self, principal):
            raise RuntimeError("sink down")

    limiter, _ = fresh_limiter()
    httpd, port = servers(limiter=limiter, metrics=FailingSink(),
                          limit_log=LogThrottle(10.0, clock=Clock()))
    body = json.dumps({"query": "Alice"}).encode()
    raw(port, post("/recall", body))
    assert raw(port, post("/recall", body)).startswith(b"HTTP/1.0 429")


def test_refusals_are_logged_once_per_caller_each(servers, caplog):
    clock = Clock()
    limiter = RateLimiter(1.0, 1, clock=clock)
    auth = TokenAuth({"acme": ACME, "globex": GLOBEX})
    httpd, port = servers(auth=auth, limiter=limiter, limit_log=LogThrottle(10.0, clock=clock))
    body = json.dumps({"query": "Alice"}).encode()
    with caplog.at_level("WARNING", logger="cortex.server"):
        for token in (ACME, GLOBEX):
            raw(port, post("/recall", body, b"Authorization: Bearer " + token.encode() + b"\r\n"))
            for _ in range(5):
                raw(port, post("/recall", body,
                               b"Authorization: Bearer " + token.encode() + b"\r\n"))
    lines = [r.getMessage() for r in caplog.records if "429" in r.getMessage()]
    assert len(lines) == 2
    assert any("principal=acme" in x for x in lines) and any("principal=globex" in x for x in lines)


def test_a_server_built_with_limits_throttles_its_refusal_log_by_itself(servers, caplog):
    router = Router({"locus": LocusBrain()})
    handler = _bound_handler(router, None, None,
                             limits=ServerLimits(rate_limit_per_s=0.001, rate_limit_burst=1))
    httpd = CortexServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02},
                     daemon=True).start()
    try:
        body = json.dumps({"query": "Alice"}).encode()
        with caplog.at_level("WARNING", logger="cortex.server"):
            for _ in range(20):
                raw(httpd.server_address[1], post("/recall", body))
        assert len([r for r in caplog.records if "429" in r.getMessage()]) == 1
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


def test_the_body_of_a_refused_request_is_still_read_before_the_connection_closes(servers):
    # An answer sent while the client is mid-upload is only seen if the server reads the
    # rest of the upload before it hangs up. Half the body is sent; after the 429 the
    # server must still be waiting for the other half, and hang up once it has it.
    limiter, _ = fresh_limiter()
    httpd, port = servers(limiter=limiter, limit_log=LogThrottle(10.0, clock=Clock()))
    raw(port, post("/recall", json.dumps({"query": "Alice"}).encode()))   # spends the burst
    body = b'{"query": "' + b"x" * 49_000 + b'"}'
    head = (b"POST /recall HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: "
            + str(len(body)).encode() + b"\r\n\r\n")
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(head + body[:10_000])
        answer = b""
        while b"rate limit exceeded" not in answer:
            chunk = sock.recv(4096)
            assert chunk, "the server hung up before the upload was finished"
            answer += chunk
        assert answer.startswith(b"HTTP/1.0 429")
        sock.settimeout(0.3)
        with pytest.raises(socket.timeout):
            sock.recv(4096)                                # still draining: no hang-up yet
        sock.settimeout(10)
        sock.sendall(body[10_000:])
        assert sock.recv(4096) == b""                      # now it hangs up, cleanly


def handler_at(address):
    h = object.__new__(CortexHandler)
    h.client_address = (address, 5555)
    return h


def test_who_is_asking_is_the_principal_or_the_address_to_a_64():
    key = CortexHandler._rate_limit_key
    one, same_64, other_64 = (handler_at("2001:db8:1:2::1"), handler_at("2001:db8:1:2:ffff::9"),
                              handler_at("2001:db8:1:3::1"))
    assert key(one, None) == key(same_64, None) != key(other_64, None)
    assert key(handler_at("::ffff:203.0.113.7"), None) == key(handler_at("203.0.113.7"), None)
    assert key(handler_at("203.0.113.7"), None) != key(handler_at("203.0.113.8"), None)
    assert key(one, "acme") == key(other_64, "acme") != key(one, "globex")
    assert key(one, "acme") != key(one, None)


# ── the plumbing from ServerLimits to a built server ──────────────────────


def test_serve_gives_its_limits_to_the_handler_and_the_server(monkeypatch):
    built = {}

    class Stub:
        def __init__(self, address, handler, **kw):
            built.update(handler=handler, kw=kw)

        def serve_forever(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr("cortex.server.CortexServer", Stub)
    router = Router({"locus": LocusBrain()})
    metrics = PrometheusTelemetry()
    try:
        serve(router, metrics=metrics, limits=ServerLimits(5, 2.0, 7))
        assert built["kw"] == {"max_connections": 5, "metrics": metrics}
        assert (built["handler"].limiter.per_s, built["handler"].limiter.burst) == (2.0, 7.0)
    finally:
        router.close()


def test_serve_streaming_gives_its_limits_to_the_handler_and_the_server(monkeypatch):
    built = {}

    class Stub:
        def __init__(self, address, handler, **kw):
            built.update(handler=handler, kw=kw)

        def serve_forever(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr("cortex.streaming_server.CortexServer", Stub)
    router = Router({"locus": LocusBrain()})
    metrics = PrometheusTelemetry()
    try:
        serve_streaming(router, metrics=metrics, limits=ServerLimits(5, 2.0, 7))
        assert built["kw"] == {"max_connections": 5, "metrics": metrics}
        assert issubclass(built["handler"], StreamingHandler)
        assert (built["handler"].limiter.per_s, built["handler"].limiter.burst) == (2.0, 7.0)
    finally:
        router.close()


def test_the_background_servers_apply_their_limits():
    router = Router({"locus": LocusBrain()})
    limits = ServerLimits(max_connections=3, rate_limit_per_s=0.001, rate_limit_burst=1)
    plain, _ = serve_background(router, limits=limits)
    streaming, port = serve_streaming_background(router, limits=limits)
    try:
        assert plain.max_connections == 3 and streaming.max_connections == 3
        assert plain.RequestHandlerClass.limiter is not None
        assert streaming.RequestHandlerClass.limiter is not None
        body = json.dumps({"query": "Alice"}).encode()
        assert raw(port, post("/recall/stream", body)).startswith(b"HTTP/1.0 200")
        assert raw(port, post("/recall/stream", body)).startswith(b"HTTP/1.0 429")
    finally:
        for httpd in (plain, streaming):
            httpd.shutdown()
            httpd.server_close()
        router.close()


# ══════════════════════════════════════════════════════════════════════════
# following the tokens file: what the server's owner is told
# ══════════════════════════════════════════════════════════════════════════


def write(path, tokens, admins=None):
    body = {"tokens": tokens}
    if admins is not None:
        body["admins"] = admins
    tmp = path.with_name(path.name + ".new")
    tmp.write_text(json.dumps(body))
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


@pytest.fixture
def tokens():
    return {name: new_token() for name in ("acme", "globex", "ops", "initech")}


@pytest.fixture
def file(tmp_path, tokens):
    path = tmp_path / "tokens.json"
    write(path, {"acme": tokens["acme"], "ops": tokens["ops"]}, ["ops"])
    return path


def bearer(token):
    return f"Bearer {token}"


class Recorder:
    def __init__(self):
        self.results = []
        self.gauges = {}

    def record_tokens_reload(self, result):
        self.results.append(result)

    def add_gauge(self, name, read):
        self.gauges[name] = read


def test_a_reload_counts_ok_and_a_bad_file_counts_error_and_recovery_counts_nothing(file, tokens):
    auth = TokenAuth.from_file(file)
    recorder = Recorder()
    follow_tokens(auth, 3600, metrics=recorder)
    try:
        write(file, {"acme": tokens["acme"], "ops": tokens["ops"], "globex": tokens["globex"]},
              ["ops"])
        auth.reload_now()
        file.write_text("{bad")
        auth.reload_now()
        assert auth.stale and recorder.gauges["tokens_file_stale"]() == 1.0
        write(file, {"acme": tokens["acme"], "ops": tokens["ops"]}, ["ops"])
        auth.reload_now()
        assert not auth.stale and recorder.gauges["tokens_file_stale"]() == 0.0
    finally:
        auth.close()
    assert recorder.results == ["ok", "error", "ok"]


def test_following_without_a_metrics_sink_is_silent(file, tokens, caplog):
    auth = TokenAuth.from_file(file)
    follow_tokens(auth, 3600, router=Router({"locus": LocusBrain()}))
    try:
        with caplog.at_level(logging.ERROR, logger="cortex.auth"):
            write(file, {"acme": tokens["acme"], "ops": tokens["ops"], "globex": tokens["globex"]},
                  ["ops"])
            assert auth.reload_now()
        assert not [r for r in caplog.records if "listener raised" in r.getMessage()]
    finally:
        auth.close()


def router_with(**kw):
    return Router({"locus": LocusBrain()}, tenants={"acme": TenantConfig()}, **kw)


@pytest.mark.parametrize("strict", [False, True])
def test_an_admin_without_a_tenant_entry_is_not_reported(strict, tokens):
    auth = TokenAuth({"acme": tokens["acme"], "ops": tokens["ops"]}, admins=["ops"])
    router = router_with(strict_tenants=strict)
    try:
        problems_ = _tenant_token_problems(router, auth, say_strict=True)
        assert not any("ops" in p for p in problems_)
    finally:
        router.close()


def test_a_strict_router_reports_a_new_principal_only_when_asked_to(tokens):
    auth = TokenAuth({"acme": tokens["acme"], "newcomer": new_token()})
    strict, lax = router_with(strict_tenants=True), router_with()
    try:
        assert _tenant_token_problems(strict, auth) == []
        said = _tenant_token_problems(strict, auth, say_strict=True)
        assert len(said) == 1 and "newcomer" in said[0] and "The router is strict" in said[0]
        quiet = _tenant_token_problems(lax, auth)                         # a lax router always says
        assert len(quiet) == 1 and "newcomer" in quiet[0] and "The router is strict" not in quiet[0]
    finally:
        strict.close()
        lax.close()


def test_reloading_a_file_that_adds_a_principal_to_a_strict_router_says_so(file, tokens, caplog):
    auth = TokenAuth.from_file(file)
    router = router_with(strict_tenants=True)
    follow_tokens(auth, 3600, router=router)
    try:
        write(file, {"acme": tokens["acme"], "ops": tokens["ops"], "newcomer": new_token()},
              ["ops"])
        with caplog.at_level(logging.WARNING, logger="cortex.server"):
            assert auth.reload_now()
        assert any("newcomer" in r.getMessage() and "The router is strict" in r.getMessage()
                   for r in caplog.records)
    finally:
        auth.close()
        router.close()


def test_starting_a_strict_router_does_not_warn_about_principals_it_refuses_on_purpose(tokens):
    from cortex.server import _startup_checks
    auth = TokenAuth({"acme": tokens["acme"], "newcomer": new_token()})
    router = router_with(strict_tenants=True)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _startup_checks(router, auth, False)
        assert not [w for w in caught if "newcomer" in str(w.message)]
    finally:
        router.close()


# ══════════════════════════════════════════════════════════════════════════
# the tokens file and its watcher
# ══════════════════════════════════════════════════════════════════════════


def test_applying_a_file_twice_is_one_reload(file, tokens):
    auth = TokenAuth.from_file(file)
    events = []
    auth.watch(3600, on_event=events.append)
    try:
        write(file, {"globex": tokens["globex"], "ops": tokens["ops"]}, ["ops"])
        assert auth.reload_now() is True
        assert auth.reload_now() is False and auth.reload_now() is False
    finally:
        auth.close()
    assert auth.reloads == 1 and [e["event"] for e in events] == ["reloaded"]


def test_a_second_watch_without_a_listener_keeps_the_first_one(file, tokens):
    auth = TokenAuth.from_file(file)
    events = []
    auth.watch(3600, on_event=events.append)
    auth.watch(3600)
    try:
        write(file, {"globex": tokens["globex"], "ops": tokens["ops"]}, ["ops"])
        auth.reload_now()
    finally:
        auth.close()
    assert [e["event"] for e in events] == ["reloaded"]


def test_the_watcher_is_a_daemon_so_it_cannot_hold_the_process_open(file):
    auth = TokenAuth.from_file(file, reload_s=3600)
    try:
        assert auth._watcher.daemon is True
    finally:
        auth.close()


def test_a_closed_watcher_can_be_started_again(file, tokens):
    auth = TokenAuth.from_file(file, reload_s=0.02)
    auth.close()
    assert not auth._watcher.is_alive()
    auth.watch(0.02)
    try:
        write(file, {"globex": tokens["globex"], "ops": tokens["ops"]}, ["ops"])
        assert poll(lambda: auth.authenticate(bearer(tokens["globex"])) == "globex")
    finally:
        auth.close()


def test_close_waits_for_a_watcher_that_is_in_the_middle_of_a_reload(file, tokens):
    auth = TokenAuth.from_file(file, reload_s=0.02)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def slow_listener(event):
        entered.set()
        release.wait(10)
        finished.set()

    auth.watch(0.02, on_event=slow_listener)
    write(file, {"globex": tokens["globex"], "ops": tokens["ops"]}, ["ops"])
    assert entered.wait(5)
    timer = threading.Timer(0.1, release.set)
    timer.start()
    try:
        auth.close()                                  # must not return before the watcher has
        assert finished.is_set()
    finally:
        release.set()
        timer.cancel()


def test_close_from_inside_a_listener_is_fine(file, tokens, caplog):
    auth = TokenAuth.from_file(file, reload_s=0.02)
    done = threading.Event()

    def on_event(event):
        try:
            auth.close()                      # runs on the watcher thread: must not join itself
        finally:
            done.set()

    auth.watch(0.02, on_event=on_event)
    thread = auth._watcher
    with caplog.at_level(logging.ERROR, logger="cortex.auth"):
        write(file, {"globex": tokens["globex"], "ops": tokens["ops"]}, ["ops"])
        assert done.wait(5)
        thread.join(5)
    assert not thread.is_alive()
    assert not [r for r in caplog.records if "listener raised" in r.getMessage()]


def test_reload_now_of_a_token_auth_with_no_file_is_a_quiet_no(tokens):
    auth = TokenAuth({"acme": tokens["acme"]})
    assert auth.reload_now() is False and not auth.stale and auth.reload_failures == 0


def test_reloads_do_not_overlap(file):
    auth = TokenAuth.from_file(file)
    done = threading.Event()
    auth._reload_lock.acquire()
    threading.Thread(target=lambda: (auth.reload_now(), done.set()), daemon=True).start()
    try:
        assert not done.wait(0.2), "reload_now ran while another reload held the lock"
    finally:
        auth._reload_lock.release()
    assert done.wait(5)


def test_reload_now_never_raises_whatever_goes_wrong_inside(file, monkeypatch):
    auth = TokenAuth.from_file(file)
    monkeypatch.setattr(TokenAuth, "_reload", lambda self, source: 1 / 0)
    assert auth.reload_now() is False
    assert auth.stale and auth.reload_failures == 1


def test_the_caller_supplied_admins_survive_every_reload(tmp_path, tokens):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"acme": tokens["acme"], "ops": tokens["ops"]}))
    os.chmod(path, 0o600)
    auth = TokenAuth.from_file(path, admins=["ops"])
    for extra in ("globex", "initech"):
        path.write_text(json.dumps({"acme": tokens["acme"], "ops": tokens["ops"],
                                    extra: tokens[extra]}))
        assert auth.reload_now() is True
        assert auth.admins == {"ops"}, f"admins lost after reloading with {extra}"


def test_a_file_that_stays_bad_is_logged_again_after_exactly_a_minute(file, caplog, monkeypatch):
    auth = TokenAuth.from_file(file)
    file.write_text("{bad")
    now = [1000.0]
    monkeypatch.setattr("cortex.auth.time.monotonic", lambda: now[0])
    errors = lambda: len([r for r in caplog.records if r.levelno == logging.ERROR])  # noqa: E731
    with caplog.at_level(logging.ERROR, logger="cortex.auth"):
        auth.reload_now()
        assert errors() == 1
        for at, expected in ((1001, 1), (1059, 1), (1060, 2), (1061, 2), (1119, 2), (1120, 3)):
            now[0] = at
            auth.reload_now()
            assert errors() == expected, (at, expected)
    assert auth.reload_failures == 1


def test_a_tokens_file_may_be_a_mebibyte_and_no_more(file, tokens):
    auth = TokenAuth.from_file(file)
    body = json.dumps({"tokens": {"acme": tokens["acme"]}}).encode()
    file.write_bytes(body + b" " * (MAX_FILE_BYTES - len(body)))             # exactly 1 MiB
    assert file.stat().st_size == 1 << 20
    assert auth.reload_now() is True and auth.principals() == ["acme"]
    # Valid JSON followed by spaces, one byte past the limit. Reading only the limit would
    # truncate it to a file that parses, and apply it.
    other = json.dumps({"tokens": {"globex": tokens["globex"]}}).encode()
    file.write_bytes(other + b" " * (MAX_FILE_BYTES + 1 - len(other)))
    assert file.stat().st_size == (1 << 20) + 1
    assert auth.reload_now() is False and auth.stale
    assert auth.principals() == ["acme"]
    with pytest.raises(ValueError, match="larger than"):
        TokenAuth.from_file(file)


def test_a_file_a_little_over_a_kilobyte_is_fine(tmp_path):
    many = {f"p{i:03d}": f"token-{i:03d}-0123456789abcdef-0123456789" for i in range(60)}
    path = tmp_path / "big.json"
    write(path, many)
    assert path.stat().st_size > 2048
    assert len(TokenAuth.from_file(path).principals()) == 60


def test_every_read_of_the_file_closes_its_descriptor(file, monkeypatch):
    auth = TokenAuth.from_file(file)
    opened, closed = [], []
    real_open, real_close = os.open, os.close

    def counting_open(path, *a, **kw):
        fd = real_open(path, *a, **kw)
        if str(path) == str(file):
            opened.append(fd)
        return fd

    def counting_close(fd):
        closed.append(fd)
        return real_close(fd)

    monkeypatch.setattr(auth_module.os, "open", counting_open)
    monkeypatch.setattr(auth_module.os, "close", counting_close)
    for _ in range(5):
        auth.reload_now()
    monkeypatch.undo()
    assert len(opened) == 5 and all(fd in closed for fd in opened)


def test_exposure_of_a_tokens_file_is_reported_as_it_is(tmp_path, tokens):
    clear = tmp_path / "clear.json"
    write(clear, {"acme": tokens["acme"]})
    os.chmod(clear, 0o644)
    with pytest.warns(RuntimeWarning, match="holds tokens in clear and is readable"):
        TokenAuth.from_file(clear)
    os.chmod(clear, 0o640)                                                  # group-readable only
    with pytest.warns(RuntimeWarning, match="holds tokens in clear and is readable"):
        TokenAuth.from_file(clear)
    mixed = tmp_path / "mixed.json"
    write(mixed, {"acme": token_digest(tokens["acme"]), "globex": tokens["globex"]})
    os.chmod(mixed, 0o644)                                                  # one digest is not all
    with pytest.warns(RuntimeWarning, match="holds tokens in clear"):
        TokenAuth.from_file(mixed)
    digests = tmp_path / "digests.json"
    write(digests, {"acme": token_digest(tokens["acme"])})
    os.chmod(digests, 0o602)                                                # others can write
    with pytest.warns(RuntimeWarning, match="writable by every user"):
        TokenAuth.from_file(digests)
    os.chmod(digests, 0o644)                                                # digests may be read
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TokenAuth.from_file(digests)
    assert auth_module._exposure_problems(tmp_path / "nothing-here.json", {}) == []


def test_a_reloaded_file_that_others_can_read_is_logged(file, tokens, caplog):
    auth = TokenAuth.from_file(file)
    write(file, {"globex": tokens["globex"]})
    os.chmod(file, 0o666)
    with caplog.at_level(logging.WARNING, logger="cortex.auth"):
        assert auth.reload_now() is True
    messages = [r.getMessage() for r in caplog.records]
    assert any("holds tokens in clear and is readable" in m for m in messages)
    assert any("writable by every user" in m for m in messages)


def test_a_dropped_admins_name_cannot_inject_into_the_log(file, tokens, caplog):
    auth = TokenAuth.from_file(file)
    nasty = "ops\x1b[31m\nFAKE LINE"
    write(file, {"acme": tokens["acme"]}, [nasty])
    events = []
    auth.watch(3600, on_event=events.append)
    try:
        with caplog.at_level(logging.WARNING, logger="cortex.auth"):
            assert auth.reload_now() is True
    finally:
        auth.close()
    lines = [r.getMessage() for r in caplog.records if "listed as an admin" in r.getMessage()]
    assert len(lines) == 1 and "\x1b" not in lines[0] and "\n" not in lines[0]
    assert events[0]["dropped_admins"] == [nasty]


def test_the_reloaded_event_names_the_admins_that_were_dropped(file, tokens):
    auth = TokenAuth.from_file(file)
    events = []
    auth.watch(3600, on_event=events.append)
    try:
        write(file, {"acme": tokens["acme"], "globex": tokens["globex"]}, ["ops", "acme"])
        auth.reload_now()
    finally:
        auth.close()
    assert events[0]["dropped_admins"] == ["ops"] and events[0]["added"] == ["globex"]


def test_only_putting_the_old_file_back_says_it_is_applied_again(file, tokens, caplog):
    auth = TokenAuth.from_file(file)
    original = file.read_text()
    with caplog.at_level(logging.WARNING, logger="cortex.auth"):
        file.write_text("{bad")
        auth.reload_now()
        write(file, {"globex": tokens["globex"]})                          # a different good file
        auth.reload_now()
        assert not [r for r in caplog.records if "is applied again" in r.getMessage()]
        file.write_text("{bad again")
        auth.reload_now()
        write(file, {"globex": tokens["globex"]})                          # the one in force again
        assert auth.reload_now() is False
        assert len([r for r in caplog.records if "is applied again" in r.getMessage()]) == 1
    assert original


def test_a_principal_with_two_tokens_is_listed_once(file, tokens):
    auth = TokenAuth.from_file(file)
    write(file, {"acme": [tokens["acme"], new_token()], "ops": tokens["ops"]}, ["ops"])
    auth.reload_now()
    assert auth.principals() == ["acme", "ops"]


# ══════════════════════════════════════════════════════════════════════════
# configuration
# ══════════════════════════════════════════════════════════════════════════


def config(tmp_path, server=""):
    path = tmp_path / "cortex.toml"
    path.write_text(DEMO + server)
    return path


def test_the_documented_bounds_of_the_config_keys_are_exact(tmp_path):
    plan = parse(config(tmp_path, "[server]\ntokens_reload_s = 3600\nmax_connections = 1000000\n"
                                  "rate_limit_per_s = 100000\nrate_limit_burst = 1000000\n"))
    assert plan.tokens_reload_s == 3600.0
    assert plan.limits == ServerLimits(1_000_000, 100_000.0, 1_000_000.0)
    for line in ("tokens_reload_s = 3600.5", "max_connections = 1000001",
                 "rate_limit_per_s = 100001", "rate_limit_burst = 1000001\nrate_limit_per_s = 1"):
        with pytest.raises(ConfigError):
            parse(config(tmp_path, "[server]\n" + line + "\n"))


def test_the_defaults_hold_when_a_server_table_names_other_keys(tmp_path):
    plan = parse(config(tmp_path, "[server]\nport = 9000\n"))
    assert plan.tokens_reload_s == 1.0 and plan.limits == ServerLimits(max_connections=256)


def test_a_loaded_deployment_carries_the_reload_interval_and_the_limits(tmp_path):
    d = load(config(tmp_path, "[server]\ntokens_reload_s = 7\nmax_connections = 9\n"))
    try:
        assert d.tokens_reload_s == 7.0 and d.limits.max_connections == 9
    finally:
        d.close()


def test_the_summary_mentions_the_reload_only_when_there_are_tokens(tmp_path):
    d = load(config(tmp_path))
    try:
        assert "a changed file is applied" not in "\n".join(summarize(d))
        d.auth = TokenAuth({"acme": ACME})
        assert "applied within 1 s" in "\n".join(summarize(d))
    finally:
        d.close()


def test_the_open_files_warning_has_a_margin_of_sixty_four_and_ignores_no_limit(tmp_path,
                                                                               monkeypatch):
    import resource
    d = load(config(tmp_path))
    try:
        d.limits = ServerLimits(max_connections=256)
        warns = lambda: any("open files" in line for line in problems(d))   # noqa: E731
        for soft, expected in ((256 + 63, True), (256 + 64, False), (-1, False)):
            monkeypatch.setattr(resource, "getrlimit", lambda which, soft=soft: (soft, soft))
            assert warns() is expected, soft
        d.limits = ServerLimits(max_connections=0)                           # no cap, nothing to say
        monkeypatch.setattr(resource, "getrlimit", lambda which: (50, 50))
        assert not warns()
    finally:
        d.close()


def test_a_deployment_or_plan_built_by_hand_has_the_documented_defaults():
    from dataclasses import MISSING, fields
    from cortex.config import Deployment, Plan
    for cls in (Deployment, Plan):
        by_name = {f.name: f for f in fields(cls)}
        assert by_name["tokens_reload_s"].default == 1.0, cls
        assert by_name["limits"].default_factory() == ServerLimits(max_connections=256), cls
        assert by_name["limits"].default is MISSING


def test_the_open_files_warning_names_the_cap_and_the_limit(tmp_path, monkeypatch):
    import resource
    d = load(config(tmp_path))
    try:
        d.limits = ServerLimits(max_connections=256)
        monkeypatch.setattr(resource, "getrlimit", lambda which: (300, 4096))
        (line,) = [x for x in problems(d) if "open files" in x]
        assert "max_connections = 256 is close to the limit of 300 open files" in line
    finally:
        d.close()


def test_an_unreadable_open_files_limit_is_not_a_crash(tmp_path, monkeypatch):
    import resource

    def broken(which):
        raise OSError("no")

    monkeypatch.setattr(resource, "getrlimit", broken)
    d = load(config(tmp_path))
    try:
        assert not any("open files" in line for line in problems(d))
    finally:
        d.close()


def test_a_platform_without_the_resource_module_just_skips_the_open_files_warning(tmp_path,
                                                                                 monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "resource", None)                       # import fails
    d = load(config(tmp_path))
    try:
        assert not any("open files" in line for line in problems(d))
    finally:
        d.close()


def test_the_proxy_warning_is_only_for_a_rate_limit_without_tokens(tmp_path):
    d = load(config(tmp_path))
    try:
        assert not any("reverse proxy" in line for line in problems(d))      # no limit, no tokens
    finally:
        d.close()


# ══════════════════════════════════════════════════════════════════════════
# `cortex serve`, with the server itself replaced by a recorder
# ══════════════════════════════════════════════════════════════════════════


@pytest.fixture
def cli(monkeypatch, capsys):
    from cortex.__main__ import main
    seen = {}

    def fake(which):
        def run(router, **kw):
            auth = kw.get("auth")
            seen[which] = dict(kw)
            seen["watching"] = bool(auth is not None and auth._watcher is not None
                                    and auth._watcher.is_alive())
            seen["auth"] = auth
            metrics = kw.get("metrics")
            seen["metrics_text"] = metrics.render() if metrics is not None else None
        return run

    monkeypatch.setattr("cortex.server.serve", fake("serve"))
    monkeypatch.setattr("cortex.streaming_server.serve_streaming", fake("streaming"))
    real_follow = follow_tokens

    def recording_follow(auth, interval_s, **kw):
        seen["follow"] = {"interval_s": interval_s, **kw}
        return real_follow(auth, interval_s, **kw)

    monkeypatch.setattr("cortex.server.follow_tokens", recording_follow)

    def run(*argv):
        code = main(["serve", *argv])
        return code, seen, capsys.readouterr().err

    return run


def tokens_file(tmp_path):
    path = tmp_path / "tokens.json"
    path.write_text(json.dumps({"acme": new_token()}))
    os.chmod(path, 0o600)
    return str(path)


def test_serve_follows_the_tokens_file_stops_following_on_exit_and_says_what_limits_apply(
        cli, tmp_path):
    code, seen, banner = cli("--tokens-file", tokens_file(tmp_path), "--max-connections", "12",
                             "--rate-limit-per-s", "3")
    assert code == 0 and seen["watching"] is True
    assert not seen["auth"]._watcher.is_alive()            # stopped when serve returned
    limits = seen["serve"]["limits"]
    assert (limits.max_connections, limits.rate_limit_per_s) == (12, 3.0)
    assert "cortex serve: connections: at most 12 open" in banner
    assert "cortex serve: rate limit: 3 recall(s) a second per caller" in banner
    assert "cortex serve: tokens file: a change is applied within 1 s" in banner


def test_serve_with_reload_off_does_not_follow_the_file(cli, tmp_path):
    code, seen, banner = cli("--tokens-file", tokens_file(tmp_path), "--tokens-reload-s", "0")
    assert code == 0 and seen["watching"] is False and seen["auth"]._watcher is None
    assert "a change is applied within" not in banner


def test_serve_hands_the_config_limits_and_the_metrics_on(cli, tmp_path):
    path = config(tmp_path, "[server]\nmax_connections = 10\nrate_limit_per_s = 2\n"
                            "[telemetry]\nmetrics = true\n")
    code, seen, _ = cli("--config", str(path), "--tokens-file", tokens_file(tmp_path))
    assert code == 0
    assert seen["serve"]["limits"] == ServerLimits(10, 2.0, None)     # the flag default is 'not given'
    assert "cortex_tokens_file_stale 0" in seen["metrics_text"]


def test_serve_streaming_hands_the_limits_on_too(cli, tmp_path):
    path = config(tmp_path, "[server]\nstreaming = true\nmax_connections = 11\n")
    code, seen, _ = cli("--config", str(path))
    assert code == 0 and seen["streaming"]["limits"].max_connections == 11


def test_serve_gives_the_followed_file_the_router_and_the_metrics(cli, tmp_path):
    # With the router, a reload that adds a principal nobody configured is reported;
    # with the metrics, reloads are counted and a bad file shows as stale.
    path = config(tmp_path, "[tenants.acme]\n[telemetry]\nmetrics = true\n")
    code, seen, _ = cli("--config", str(path), "--tokens-file", tokens_file(tmp_path),
                        "--tokens-reload-s", "7")
    assert code == 0
    follow = seen["follow"]
    assert follow["interval_s"] == 7.0
    assert follow["router"] is not None and set(follow["router"]._tenants) == {"acme"}
    assert isinstance(follow["metrics"], PrometheusTelemetry)


def test_the_tokens_reload_flag_accepts_its_documented_ends():
    from cortex.__main__ import _server_settings
    ns = SimpleNamespace(tokens_reload_s=3600, max_connections=None, rate_limit_per_s=None,
                         rate_limit_burst=None, max_inflight_per_caller=None)
    assert _server_settings(ns, None)[1:] == (3600, None)
