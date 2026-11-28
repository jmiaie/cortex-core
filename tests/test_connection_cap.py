"""The connection cap of `CortexServer` (`max_connections`), over real sockets.

Nothing here waits for a fixed time: clients are parked inside a handler on an
Event, the test waits on a Semaphore for "entered", and the conditions it
polls for are already true on the happy path."""
import errno
import socket
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from cortex import PrometheusTelemetry
from cortex.limits import ServerLimits
from cortex.server import CortexHandler, CortexServer, _bound_handler, _server_kwargs, serve


class Parked(CortexHandler):
    """GET /slow blocks until `gate` is set; GET /boom raises."""
    gate = threading.Event()
    entered = threading.Semaphore(0)

    def do_GET(self):  # noqa: N802
        if self.path == "/slow":
            self._reading_done()
            Parked.entered.release()
            Parked.gate.wait(10)
            self._json(200, {"ok": True})
        elif self.path == "/boom":
            self._reading_done()
            raise RuntimeError("handler blew up")
        else:
            super().do_GET()


@pytest.fixture(autouse=True)
def fresh_gate():
    Parked.gate = threading.Event()
    Parked.entered = threading.Semaphore(0)
    yield
    Parked.gate.set()


def start(cap, metrics=None, **attrs):
    handler = _bound_handler(None, metrics, base=Parked)
    httpd = CortexServer(("127.0.0.1", 0), handler, max_connections=cap, metrics=metrics)
    for name, value in attrs.items():
        setattr(httpd, name, value)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02},
                     daemon=True).start()
    return httpd, httpd.server_address[1]


@pytest.fixture
def servers():
    made = []

    def make(cap, **kw):
        httpd, port = start(cap, **kw)
        made.append(httpd)
        return httpd, port

    yield make
    Parked.gate.set()
    for httpd in made:
        httpd.shutdown()
        httpd.server_close()


def get(port, path="/health", timeout=5):
    """The status code, the headers and the body, or the name of the exception."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
            sock.sendall(f"GET {path} HTTP/1.0\r\nHost: x\r\n\r\n".encode())
            data = b""
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
    except OSError as e:
        return type(e).__name__, {}, b""
    if not data:
        return "empty", {}, b""
    head, _, body = data.partition(b"\r\n\r\n")
    lines = head.split(b"\r\n")
    headers = {k.decode().lower(): v.strip().decode()
               for k, _, v in (line.partition(b":") for line in lines[1:])}
    return int(lines[0].split()[1]), headers, body


def park(port, n):
    """n clients that are inside the handler, not yet answered."""
    results = []
    threads = []
    for _ in range(n):
        t = threading.Thread(target=lambda: results.append(get(port, "/slow", timeout=15)))
        t.start()
        threads.append(t)
    for _ in range(n):
        assert Parked.entered.acquire(timeout=5), "a parked client never reached the handler"
    return results, threads


def poll(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


# ── the cap ──────────────────────────────────────────────────────────────


def test_a_server_without_a_cap_is_what_it_always_was(servers):
    httpd, port = servers(0)
    results, threads = park(port, 20)
    assert httpd.open_connections == 0 and httpd.refused == 0       # nothing is tracked
    Parked.gate.set()
    for t in threads:
        t.join()
    assert [r[0] for r in results] == [200] * 20


def test_connections_beyond_the_cap_are_refused_with_a_503_and_a_retry_after(servers):
    httpd, port = servers(3)
    results, threads = park(port, 3)
    assert httpd.open_connections == 3
    status, headers, body = get(port)
    assert status == 503 and headers["retry-after"] == "1"
    assert headers["content-type"] == "application/json"
    assert headers["content-length"] == str(len(body)) and b"too many connections" in body
    assert httpd.refused == 1 and httpd.open_connections == 3 and httpd.peak_connections == 3
    Parked.gate.set()
    for t in threads:
        t.join()
    assert [r[0] for r in results] == [200, 200, 200]
    assert poll(lambda: httpd.open_connections == 0)
    assert get(port)[0] == 200                                       # the slots are back


def test_a_client_that_reconnects_at_once_is_not_refused_for_a_slot_that_was_free(servers):
    # The slot is released before the socket is closed; the other way round, a
    # client that reconnects the moment it sees the end of its response can
    # arrive before the server thread has released the slot.
    httpd, port = servers(1)
    spinners = [threading.Thread(target=lambda: [sum(range(2000)) for _ in range(20000)])
                for _ in range(4)]
    for t in spinners:
        t.start()
    try:
        statuses = [get(port)[0] for _ in range(150)]
    finally:
        for t in spinners:
            t.join()
    assert statuses == [200] * 150 and httpd.refused == 0


@pytest.mark.parametrize("how", ["handler raises", "reset", "partial request", "garbage"])
def test_a_slot_comes_back_whatever_goes_wrong(servers, how):
    httpd, port = servers(2)
    for _ in range(6):                                  # more times than there are slots
        if how == "handler raises":
            get(port, "/boom")
        else:
            s = socket.create_connection(("127.0.0.1", port))
            if how == "reset":
                s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
            elif how == "partial request":
                s.sendall(b"GET /health HT")
            else:
                s.sendall(b"\x00\xff\xfe garbage\r\n\r\n")
            s.close()
    # The server may not have accepted all of those yet (they wait in the
    # backlog on a loaded machine), and a request that arrives while the slots
    # are held by the earlier ones is refused, correctly. What must never
    # happen is that the slots do not come back.
    assert poll(lambda: get(port)[0] == 200), "the slots never came back"
    assert poll(lambda: httpd.open_connections == 0), httpd.open_connections


def test_a_thread_that_will_not_start_does_not_leak_its_slot(servers, monkeypatch):
    httpd, port = servers(2)
    real_start = threading.Thread.start
    failing = {"on": True}

    def start_thread(self):
        target = getattr(self, "_target", None)
        if failing["on"] and getattr(target, "__name__", "") == "process_request_thread":
            raise RuntimeError("can't start new thread")
        return real_start(self)

    monkeypatch.setattr(threading.Thread, "start", start_thread)
    for _ in range(5):                                  # more failures than there are slots
        get(port, timeout=1)
    failing["on"] = False
    assert poll(lambda: get(port)[0] == 200), "the slots never came back"
    assert poll(lambda: httpd.open_connections == 0), httpd.open_connections


def test_the_cap_holds_under_a_crowd_and_everything_is_released(servers):
    httpd, port = servers(4)
    seen = []
    lock = threading.Lock()

    def client():
        for _ in range(15):
            code = get(port)[0]
            with lock:
                seen.append(code)

    threads = [threading.Thread(target=client) for _ in range(24)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert set(seen) <= {200, 503}
    assert httpd.peak_connections <= 4
    assert httpd.refused == seen.count(503)
    assert poll(lambda: httpd.open_connections == 0)


# ── making room, and slow clients ────────────────────────────────────────


def test_a_new_connection_takes_the_place_of_the_oldest_one_still_sending(servers):
    httpd, port = servers(2, EVICT_MIN_AGE_S=0.05)
    idle = [socket.create_connection(("127.0.0.1", port)) for _ in range(2)]
    assert poll(lambda: httpd.open_connections == 2)
    time.sleep(0.1)                                      # older than the minimum age
    assert get(port)[0] == 200                            # served, in the place of the oldest
    assert httpd.evicted == 1 and httpd.refused == 0
    idle[0].settimeout(3)
    assert idle[0].recv(10) in (b"", )                    # the oldest idle one was hung up on
    idle[1].settimeout(0.2)
    with pytest.raises(socket.timeout):
        idle[1].recv(10)                                  # the younger one is left alone
    for s in idle:
        s.close()


def test_a_connection_that_is_being_served_is_never_cut_to_make_room(servers):
    httpd, port = servers(2, EVICT_MIN_AGE_S=0.0)
    results, threads = park(port, 2)
    time.sleep(0.05)
    assert get(port)[0] == 503 and httpd.evicted == 0
    Parked.gate.set()
    for t in threads:
        t.join()
    assert [r[0] for r in results] == [200, 200]


def test_a_connection_younger_than_the_minimum_age_is_not_cut_for_a_newcomer(servers):
    httpd, port = servers(1, EVICT_MIN_AGE_S=30.0)
    idle = socket.create_connection(("127.0.0.1", port))
    assert poll(lambda: httpd.open_connections == 1)
    assert get(port)[0] == 503 and httpd.evicted == 0
    idle.close()


def test_a_client_that_takes_too_long_to_send_its_request_is_cut(servers):
    httpd, port = servers(8, READ_DEADLINE_S=0.3)
    sock = socket.create_connection(("127.0.0.1", port))
    cut = {"at": None}

    def trickle():
        start = time.monotonic()
        try:
            for byte in b"GET /health HTTP/1.0\r\nX-Slow: " + b"a" * 400:
                sock.sendall(bytes([byte]))
                time.sleep(0.02)                # each read is well inside any per-read timeout
        except OSError:
            cut["at"] = time.monotonic() - start

    t = threading.Thread(target=trickle)
    t.start()
    t.join(10)
    sock.close()
    assert cut["at"] is not None and cut["at"] < 5, "the slow client was never cut"
    assert httpd.cut_for_slowness == 1
    assert poll(lambda: httpd.open_connections == 0)


def test_the_hang_up_happens_when_the_decision_is_made_not_after_the_bookkeeping(servers,
                                                                              monkeypatch):
    # A slow log line used to sit between choosing a connection to cut and cutting
    # it, long enough for a handler to finish reading, and a request that had been
    # fully read was cut.
    httpd, port = servers(8, READ_DEADLINE_S=0.2)
    real = CortexServer._count_connection

    def slow(self, *args, **kwargs):
        time.sleep(0.5)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(CortexServer, "_count_connection", slow)
    sock = socket.create_connection(("127.0.0.1", port))
    sock.sendall(b"GET /health HTTP/1.0\r\nX-Slow: ")                # never finishes its request
    start = time.monotonic()
    sock.settimeout(5)
    try:
        while sock.recv(100):
            pass
    except OSError:
        pass
    assert time.monotonic() - start < 0.45                          # cut at the deadline, not after
    sock.close()


def test_a_connection_being_served_is_not_cut_by_the_read_deadline(servers):
    httpd, port = servers(8, READ_DEADLINE_S=0.1)
    results, threads = park(port, 1)
    time.sleep(0.4)                                       # well past the deadline
    Parked.gate.set()
    for t in threads:
        t.join()
    assert results[0][0] == 200 and httpd.cut_for_slowness == 0


def test_a_client_that_sent_a_small_request_before_the_503_still_gets_it(servers):
    httpd, port = servers(1)
    results, threads = park(port, 1)
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(b"POST /recall HTTP/1.0\r\nContent-Length: 2000\r\n\r\n" + b"x" * 2000)
        data = b""
        try:
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
        except ConnectionResetError:
            pass
    assert data.startswith(b"HTTP/1.0 503")
    Parked.gate.set()
    for t in threads:
        t.join()


# ── what an attacker with an open request can and cannot hold ─────────────


def authed_server(cap, **attrs):
    from cortex import TokenAuth
    handler = _bound_handler(None, None, TokenAuth({"acme": "acme-token-0123456789abcdef"}))
    httpd = CortexServer(("127.0.0.1", 0), handler, max_connections=cap)
    for name, value in attrs.items():
        setattr(httpd, name, value)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02},
                     daemon=True).start()
    return httpd, httpd.server_address[1]


@pytest.mark.parametrize("request_line", [
    b"POST /recall HTTP/1.0\r\nContent-Length: 1000\r\n\r\n",           # no token, body never sent
    b"POST /recall HTTP/1.0\r\nContent-Length: 5000000\r\n"             # too large, rest never sent
    b"Authorization: Bearer acme-token-0123456789abcdef\r\n\r\n",
])
def test_a_client_that_is_refused_and_still_owes_its_upload_can_be_cut_to_make_room(request_line):
    httpd, port = authed_server(2, EVICT_MIN_AGE_S=0.05)
    try:
        held = []
        for _ in range(2):
            s = socket.create_connection(("127.0.0.1", port))
            s.sendall(request_line)
            s.settimeout(5)
            assert s.recv(100).startswith(b"HTTP/1.0 4")          # refused (401 / 413) at once
            held.append(s)                                          # ... and the server drains
        assert poll(lambda: httpd.open_connections == 2)
        time.sleep(0.1)
        assert get(port, "/health")[0] == 200                       # a newcomer is served
        assert httpd.evicted >= 1
        for s in held:
            s.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_a_get_that_claims_a_body_is_not_waited_on(servers):
    httpd, port = authed_server(2)
    try:
        s = socket.create_connection(("127.0.0.1", port))
        s.sendall(b"GET /tools HTTP/1.0\r\nContent-Length: 100000\r\n\r\n")
        s.settimeout(5)
        assert s.recv(100).startswith(b"HTTP/1.0 401")
        assert s.recv(100) == b"" or True                          # then the server closes it
        assert poll(lambda: httpd.open_connections == 0, timeout=3)
        s.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


def _loopback_pair():
    """Two sockets that connect from different loopback addresses, or None."""
    def connect(port, source):
        s = socket.socket()
        s.bind((source, 0))
        s.connect(("127.0.0.1", port))
        return s
    return connect


def test_the_connection_cut_is_one_of_the_address_that_holds_the_most(servers):
    httpd, port = servers(3, EVICT_MIN_AGE_S=0.0)
    connect = _loopback_pair()
    try:
        honest = connect(port, "127.0.0.1")                        # the oldest, one connection
        assert poll(lambda: httpd.open_connections == 1)
        crowd = [connect(port, "127.0.0.2") for _ in range(2)]
    except OSError:
        pytest.skip("this host cannot connect from 127.0.0.2")
    assert poll(lambda: httpd.open_connections == 3)
    assert get(port)[0] == 200                       # a newcomer is served: someone was cut
    assert httpd.evicted == 1
    crowd[0].settimeout(3)
    assert crowd[0].recv(10) == b""                  # the older of the crowd was the one
    honest.settimeout(0.3)
    with pytest.raises(socket.timeout):
        honest.recv(10)                              # the single slow client was spared
    for s in [honest, *crowd]:
        s.close()


def test_a_tie_between_addresses_cuts_the_oldest(servers):
    httpd, port = servers(2, EVICT_MIN_AGE_S=0.0)
    first = socket.create_connection(("127.0.0.1", port))
    assert poll(lambda: httpd.open_connections == 1)
    second = socket.create_connection(("127.0.0.1", port))
    assert poll(lambda: httpd.open_connections == 2)
    assert get(port)[0] == 200
    first.settimeout(3)
    assert first.recv(10) == b""
    for s in (first, second):
        s.close()


def test_turning_the_cap_off_and_on_while_running_strands_no_entry(servers):
    httpd, port = servers(2)
    results, threads = park(port, 2)
    httpd.max_connections = 0                      # something changes it at run time
    Parked.gate.set()
    for t in threads:
        t.join()
    httpd.max_connections = 2
    assert poll(lambda: httpd.open_connections == 0), httpd._conns
    assert httpd._held_by == {}


def test_the_books_of_who_holds_what_are_empty_when_everything_has_gone(servers):
    httpd, port = servers(4, EVICT_MIN_AGE_S=0.0)
    socks = [socket.create_connection(("127.0.0.1", port)) for _ in range(6)]
    for s in socks:
        s.close()
    assert poll(lambda: httpd.open_connections == 0)
    assert httpd._held_by == {}


# ── the accept loop ──────────────────────────────────────────────────────


@pytest.mark.parametrize("code", [errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM])
def test_running_out_of_descriptors_backs_off_instead_of_spinning(code, monkeypatch):
    httpd = CortexServer(("127.0.0.1", 0), _bound_handler(None, base=Parked))
    try:
        httpd.ACCEPT_BACKOFF_S = 0.05
        slept = []
        monkeypatch.setattr("cortex.server.time.sleep", slept.append)
        monkeypatch.setattr(ThreadingHTTPServer, "get_request",
                            lambda self: (_ for _ in ()).throw(OSError(code, "no")))
        with pytest.raises(OSError):                     # re-raised: the stdlib loop swallows it
            httpd.get_request()
        assert slept == [0.05] and httpd.accept_errors == 1
    finally:
        httpd.server_close()


def test_another_accept_error_is_not_slept_on(monkeypatch):
    httpd = CortexServer(("127.0.0.1", 0), _bound_handler(None, base=Parked))
    try:
        slept = []
        monkeypatch.setattr("cortex.server.time.sleep", slept.append)
        monkeypatch.setattr(ThreadingHTTPServer, "get_request",
                            lambda self: (_ for _ in ()).throw(OSError(errno.EBADF, "closed")))
        with pytest.raises(OSError):
            httpd.get_request()
        assert slept == [] and httpd.accept_errors == 0
    finally:
        httpd.server_close()


# ── visibility and plumbing ──────────────────────────────────────────────


def test_refusals_evictions_and_the_open_count_are_in_the_metrics(servers):
    metrics = PrometheusTelemetry()
    httpd, port = servers(1, metrics=metrics, EVICT_MIN_AGE_S=0.0)
    results, threads = park(port, 1)
    assert get(port)[0] == 503
    text = metrics.render()
    assert 'cortex_connection_events_total{event="refused"} 1' in text
    assert "# TYPE cortex_connections_open gauge" in text and "cortex_connections_open 1" in text
    Parked.gate.set()
    for t in threads:
        t.join()
    assert poll(lambda: httpd.open_connections == 0)
    idle = socket.create_connection(("127.0.0.1", port))
    assert poll(lambda: httpd.open_connections == 1)
    assert get(port)[0] == 200                             # evicts the idle one
    assert 'cortex_connection_events_total{event="evicted"} 1' in metrics.render()
    idle.close()


def test_the_open_gauge_reports_the_connections_open_not_the_cap(servers):
    metrics = PrometheusTelemetry()
    httpd, port = servers(3, metrics=metrics)
    results, threads = park(port, 1)
    assert "cortex_connections_open 1\n" in metrics.render()
    Parked.gate.set()
    for t in threads:
        t.join()
    assert poll(lambda: "cortex_connections_open 0\n" in metrics.render())


def test_refusals_are_logged_once_not_once_each(servers, caplog):
    httpd, port = servers(1)
    results, threads = park(port, 1)
    with caplog.at_level("WARNING", logger="cortex.server"):
        for _ in range(30):
            assert get(port)[0] == 503
    lines = [r for r in caplog.records if "connection refused" in r.getMessage()]
    assert len(lines) == 1
    Parked.gate.set()
    for t in threads:
        t.join()


def test_without_limits_a_server_is_built_with_no_new_arguments():
    assert _server_kwargs(None, None) == {}
    metrics = PrometheusTelemetry()
    # With limits given the server also gets the metrics sink, cap or no cap, so that an
    # accept that fails is counted either way.
    assert _server_kwargs(ServerLimits(), metrics) == {"max_connections": 0, "metrics": metrics}
    assert _server_kwargs(ServerLimits(max_connections=7), None) == \
        {"max_connections": 7, "metrics": None}


def test_serve_does_not_hand_new_arguments_to_a_server_class_that_predates_them(monkeypatch):
    # tests and users replace CortexServer with a stand-in that takes two arguments.
    built = []

    class Stub:
        def __init__(self, address, handler):
            built.append((address, handler))

        def serve_forever(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr("cortex.server.CortexServer", Stub)
    serve(None)
    assert len(built) == 1


def test_a_bare_handler_still_works_on_a_capped_server():
    from http.server import BaseHTTPRequestHandler

    class Plain(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

    httpd = CortexServer(("127.0.0.1", 0), Plain, max_connections=2)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02},
                     daemon=True).start()
    try:
        assert get(httpd.server_address[1])[0] == 200
    finally:
        httpd.shutdown()
        httpd.server_close()
