"""The HTTP server with bearer-token auth, request validation and per-tenant
configuration, over real sockets, for /recall and /recall/stream."""
import http.client
import json
import warnings

import pytest

from cortex import (InMemoryTelemetry, PrometheusTelemetry, Router, TenantConfig, TokenAuth,
                    Trust, TrustPolicy, TrustRule, deny_force_modes, principal_allowlist)
from cortex.adapters.base import Brain, Result
from cortex.adapters.locus import LocusBrain
from cortex.server import MAX_BODY_BYTES, MAX_LIMIT, parse_recall, serve_background
from cortex.streaming_server import parse_sse, serve_streaming_background

ACME = "acme-token-0123456789abcdef"
GLOBEX = "globex-token-0123456789abcdef"
OPS = "ops-token-0123456789abcdef"


def _auth():
    return TokenAuth({"acme": ACME, "globex": GLOBEX, "ops": OPS}, admins=["ops"])


def call(port, method, path, body=None, token=None, headers=None, raw=None):
    """-> (status, headers, parsed body or text)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    hdrs = dict(headers or {})
    if token is not None:
        hdrs["Authorization"] = f"Bearer {token}"
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    if data is not None:
        hdrs.setdefault("Content-Type", "application/json")
    try:
        conn.request(method, path, body=data, headers=hdrs)
        resp = conn.getresponse()
        text = resp.read().decode("utf-8")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = text
        return resp.status, dict(resp.getheaders()), parsed
    finally:
        conn.close()


def raw_exchange(port, request: bytes) -> bytes:
    """Send bytes and read until the server closes: a response can arrive in
    several pieces, so one recv is not the whole answer."""
    import socket
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(request)
        chunks = []
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
    return b"".join(chunks)


def headers_only(port, method, path, content_length, token=None):
    """Send the request line and headers announcing a body, but no body: what
    the server does must not depend on reading it. -> (status, parsed body)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest(method, path)
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(content_length))
        if token is not None:
            conn.putheader("Authorization", f"Bearer {token}")
        conn.endheaders()
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


@pytest.fixture(scope="module")
def _servers():
    """One router behind auth, served by both the plain and the streaming
    server for the whole module (stopping a server takes half a second)."""
    events = InMemoryTelemetry()
    router = Router({"locus": LocusBrain()}, telemetry=events,
                    authorizer=principal_allowlist({"acme"}))
    plain, plain_port = serve_background(router, auth=_auth(), metrics=PrometheusTelemetry())
    stream, stream_port = serve_streaming_background(router, auth=_auth(),
                                                     metrics=PrometheusTelemetry())
    yield {"json": (plain_port, "/recall"), "stream": (stream_port, "/recall/stream")}, events
    for httpd in (plain, stream):
        httpd.shutdown()
        httpd.server_close()
    router.close()


@pytest.fixture(params=["json", "stream"])
def served(request, _servers):
    """-> (port, recall path, telemetry), with the telemetry emptied."""
    ports, events = _servers
    events.events.clear()
    port, path = ports[request.param]
    return port, path, events


# ── authentication ───────────────────────────────────────────────────────


def test_request_without_a_token_is_refused(served):
    port, path, events = served
    status, headers, body = call(port, "POST", path, {"query": "Alice"})
    assert status == 401 and headers["WWW-Authenticate"].startswith("Bearer")
    assert body == {"error": "missing or invalid bearer token"}
    assert events.events == []  # the router was never reached


@pytest.mark.parametrize("header", [
    "Bearer wrong-token-0123456789", f"Basic {ACME}", ACME, "Bearer", f"Bearer {ACME}x",
])
def test_wrong_credentials_get_the_same_answer_as_none(served, header):
    port, path, events = served
    status, headers, body = call(port, "POST", path, {"query": "Alice"},
                                 headers={"Authorization": header})
    assert status == 401 and body == {"error": "missing or invalid bearer token"}
    assert "WWW-Authenticate" in headers and events.events == []


def test_two_authorization_headers_are_refused(served):
    port, path, _ = served
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("POST", path)
        conn.putheader("Authorization", "Bearer wrong-token-0123456789")
        conn.putheader("Authorization", f"Bearer {ACME}")
        data = json.dumps({"query": "Alice"}).encode()
        conn.putheader("Content-Length", str(len(data)))
        conn.endheaders(data)
        assert conn.getresponse().status == 401
    finally:
        conn.close()


def test_token_decides_the_principal(served):
    port, path, events = served
    for token, principal in ((ACME, "acme"), (GLOBEX, "globex")):
        status, _, _ = call(port, "POST", path, {"query": "Alice"}, token=token)
        assert status == 200
        assert events.events[-1]["principal"] == principal


def test_body_cannot_name_another_principal(served):
    port, path, events = served
    before = len(events.events)
    status, _, body = call(port, "POST", path, {"query": "Alice", "principal": "globex"},
                           token=ACME)
    assert status == 403 and body == {"error": "principal does not match the token"}
    assert len(events.events) == before
    # Naming yourself is harmless.
    status, _, _ = call(port, "POST", path, {"query": "Alice", "principal": "acme"}, token=ACME)
    assert status == 200 and events.events[-1]["principal"] == "acme"


def test_the_authorizer_sees_the_authenticated_principal(served):
    # Only acme may force a full fan-out. globex cannot get it by any body.
    port, path, _ = served
    request = {"query": "Alice", "gate": "force_fanout"}
    assert call(port, "POST", path, request, token=ACME)[0] == 200
    status, _, body = call(port, "POST", path, request, token=GLOBEX)
    assert status == 403 and "force_fanout" in body["error"]
    assert call(port, "POST", path, {**request, "principal": "acme"}, token=GLOBEX)[0] == 403


def test_health_stays_open_and_everything_else_needs_a_token(served):
    port, _, _ = served
    status, _, body = call(port, "GET", "/health")
    assert status == 200 and body == {"ok": True}
    assert call(port, "GET", "/tools")[0] == 401
    assert call(port, "GET", "/metrics")[0] == 401
    assert call(port, "GET", "/tools", token=ACME)[0] == 200
    assert call(port, "GET", "/nope")[0] == 404


def test_metrics_need_an_admin_principal(served):
    # /metrics carries per-principal counters: one tenant must not read
    # another's traffic.
    port, _, _ = served
    status, _, body = call(port, "GET", "/metrics", token=ACME)
    assert status == 403 and "admin" in body["error"]
    status, headers, _ = call(port, "GET", "/metrics", token=OPS)
    assert status == 200 and headers["Content-Type"].startswith("text/plain")


def test_unauthenticated_request_is_refused_before_its_body_is_read(served):
    port, path, _ = served
    status, body = headers_only(port, "POST", path, content_length=10 ** 9)
    assert status == 401 and "bearer token" in body["error"]


# ── without auth ─────────────────────────────────────────────────────────


def test_without_auth_recall_takes_no_principal_from_the_body():
    # It never has. An authorizer that allows only some principals must not
    # be satisfied by a caller naming one of them.
    events = InMemoryTelemetry()
    router = Router({"locus": LocusBrain()}, telemetry=events,
                    authorizer=principal_allowlist({"vip"}))
    httpd, port = serve_background(router)
    try:
        assert call(port, "POST", "/recall", {"query": "Alice", "principal": "vip"})[0] == 200
        assert events.events[-1]["principal"] is None
        forced = {"query": "Alice", "gate": "force_fanout", "principal": "vip"}
        assert call(port, "POST", "/recall", forced)[0] == 403
        # A token is ignored, not required.
        assert call(port, "POST", "/recall", {"query": "Alice"}, token="whatever")[0] == 200
        assert call(port, "GET", "/tools")[0] == 200
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


def test_without_auth_recall_on_the_streaming_server_takes_no_principal_either():
    # The streaming server serves /recall too. The rule is per route, not per
    # server.
    events = InMemoryTelemetry()
    router = Router({"locus": LocusBrain()}, telemetry=events,
                    authorizer=principal_allowlist({"vip"}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the authorizer-without-auth warning, tested below
        httpd, port = serve_streaming_background(router)
    try:
        forced = {"query": "Alice", "gate": "force_fanout", "principal": "vip"}
        assert call(port, "POST", "/recall", forced)[0] == 403
        assert call(port, "POST", "/recall", {"query": "Alice", "principal": "vip"})[0] == 200
        assert events.events[-1]["principal"] is None
        assert call(port, "POST", "/recall/stream", forced)[0] == 200  # as it always has
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


def test_without_auth_the_stream_takes_the_principal_from_the_body_as_before():
    events = InMemoryTelemetry()
    router = Router({"locus": LocusBrain()}, telemetry=events)
    httpd, port = serve_streaming_background(router)
    try:
        assert call(port, "POST", "/recall/stream", {"query": "Alice", "principal": "acme"})[0] == 200
        assert events.events[-1]["principal"] == "acme"
        assert call(port, "POST", "/recall/stream", {"query": "Alice"})[0] == 200
        assert events.events[-1]["principal"] is None
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


# ── startup checks ───────────────────────────────────────────────────────


def _warnings_from(start, router, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        httpd, _ = start(router, **kwargs)
    httpd.shutdown()
    httpd.server_close()
    return [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]


def test_tenants_without_auth_warn_on_both_servers():
    router = Router({"locus": LocusBrain()}, tenants={"acme": TenantConfig()})
    plain = _warnings_from(serve_background, router)
    stream = _warnings_from(serve_streaming_background, router)
    router.close()
    assert len(plain) == 1 and "no tenant's configuration applies" in plain[0]
    assert len(stream) == 1 and "any caller can select any tenant" in stream[0]


def test_authorizer_without_auth_warns_where_the_principal_is_caller_claimed():
    router = Router({"locus": LocusBrain()}, authorizer=principal_allowlist({"vip"}))
    assert _warnings_from(serve_background, router) == []  # /recall has no principal
    stream = _warnings_from(serve_streaming_background, router)
    router.close()
    assert len(stream) == 1 and "any caller can claim an allowed one" in stream[0]


def test_tokens_and_tenants_that_do_not_line_up_warn():
    # A typo between the two files silently gives a tenant the router's
    # default policy, which may be more permissive than its own.
    tenants = {"acme": TenantConfig(), "globex": TenantConfig(), "initech": TenantConfig()}
    router = Router({"locus": LocusBrain()}, tenants=tenants)
    auth = TokenAuth({"Acme": ACME, "globex": GLOBEX, "ops": OPS}, admins=["ops"])
    messages = _warnings_from(serve_background, router, auth=auth)
    router.close()
    assert any("token but no tenant entry: ['Acme']" in m for m in messages)
    assert any("no token maps to: ['acme', 'initech']" in m for m in messages)
    assert not any("ops" in m for m in messages)  # admins need no tenant entry


def test_matching_configuration_and_plain_servers_are_silent():
    tenants = {"acme": TenantConfig(), "globex": TenantConfig()}
    router = Router({"locus": LocusBrain()}, tenants=tenants)
    assert _warnings_from(serve_background, router, auth=_auth()) == []
    assert _warnings_from(serve_streaming_background, router, auth=_auth()) == []
    router.close()
    plain = Router({"locus": LocusBrain()})
    assert _warnings_from(serve_background, plain) == []
    assert _warnings_from(serve_streaming_background, plain) == []
    plain.close()


def test_strict_tenants_refuse_a_principal_with_no_entry_over_http():
    router = Router({"locus": LocusBrain()}, tenants={"acme": TenantConfig()},
                    strict_tenants=True)
    auth = TokenAuth({"acme": ACME, "Acme": GLOBEX})  # the second is a typo
    messages = _warnings_from(serve_background, router, auth=auth)
    assert not any("no tenant entry" in m for m in messages)  # refused, so not silent
    httpd, port = serve_background(router, auth=auth)
    try:
        assert call(port, "POST", "/recall", {"query": "Alice"}, token=ACME)[0] == 200
        status, _, body = call(port, "POST", "/recall", {"query": "Alice"}, token=GLOBEX)
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()
    assert status == 500 and body == {"error": "internal error", "type": "TenantConfigError"}


# ── request validation ───────────────────────────────────────────────────


@pytest.mark.parametrize("body, message", [
    ({}, "missing required field: query"),
    ({"query": ""}, "non-empty string"),
    ({"query": "   "}, "non-empty string"),
    ({"query": 5}, "non-empty string"),
    ({"query": ["a"]}, "non-empty string"),
    ({"query": "x" * 9000}, "longer than"),
    ({"query": "q", "limit": "5"}, "limit"),
    ({"query": "q", "limit": 0}, "limit"),
    ({"query": "q", "limit": -1}, "limit"),
    ({"query": "q", "limit": MAX_LIMIT + 1}, "limit"),
    ({"query": "q", "limit": 2.5}, "limit"),
    ({"query": "q", "limit": True}, "limit"),
    ({"query": "q", "gate": "sudo"}, "gate"),
    ({"query": "q", "accuracy_hint": "max"}, "accuracy_hint"),
    ({"query": "q", "deadline_ms": "soon"}, "deadline_ms"),
    ({"query": "q", "deadline_ms": -5}, "deadline_ms"),
    ({"query": "q", "deadline_ms": True}, "deadline_ms"),
    ({"query": "q", "deadline_ms": False}, "deadline_ms"),
    ({"query": "q", "principal": {"name": "acme"}}, "principal"),
    ({"query": "q", "principal": ["acme"]}, "principal"),
    ({"query": "q", "principal": "x" * 500}, "principal"),
])
def test_bad_requests_are_400_not_500(served, body, message):
    port, path, events = served
    before = len(events.events)
    status, _, answer = call(port, "POST", path, body, token=ACME)
    assert status == 400 and message in answer["error"]
    assert len(events.events) == before


@pytest.mark.parametrize("raw", [b"[1, 2]", b'"query"', b"null", b"{not json", b"\xff\xfe"])
def test_bodies_that_are_not_a_json_object_are_400(served, raw):
    port, path, _ = served
    assert call(port, "POST", path, raw=raw, token=ACME)[0] == 400


def test_oversized_body_is_refused_from_its_declared_length(served):
    port, path, _ = served
    status, body = headers_only(port, "POST", path, MAX_BODY_BYTES + 1, token=ACME)
    assert status == 413 and "larger than" in body["error"]
    status, body = headers_only(port, "POST", path, "many", token=ACME)
    assert status == 400 and "Content-Length" in body["error"]
    status, body = headers_only(port, "POST", path, -5, token=ACME)
    assert status == 400


def test_valid_optional_fields_are_accepted(served):
    port, path, _ = served
    body = {"query": "Alice", "limit": 3, "gate": "auto", "accuracy_hint": "normal",
            "deadline_ms": 500, "unknown_field": 1}
    assert call(port, "POST", path, body, token=ACME)[0] == 200


def test_parse_recall_defaults():
    defaults = {"query": "q", "limit": 5, "gate": "auto", "accuracy_hint": None,
                "deadline_ms": None, "principal": None}
    assert parse_recall({"query": "q"}) == defaults
    assert parse_recall({"query": "q", "limit": MAX_LIMIT})["limit"] == MAX_LIMIT
    # null means "not given"; 0 has always meant "no deadline"; "" is no principal.
    assert parse_recall({"query": "q", "limit": None, "gate": None, "accuracy_hint": None,
                         "deadline_ms": None, "principal": None}) == defaults
    assert parse_recall({"query": "q", "deadline_ms": 0, "principal": ""}) == defaults
    assert parse_recall({"query": "q", "deadline_ms": 10 ** 12})["deadline_ms"] == 10 ** 12


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_are_refused(literal):
    import json as _json
    from cortex.server import BadRequest
    for field in ("deadline_ms", "limit"):
        body = _json.loads('{"query": "q", "%s": %s}' % (field, literal))
        with pytest.raises(BadRequest):
            parse_recall(body)


def test_internal_errors_do_not_leak_their_text():
    class Leaky(Brain):
        name, trust, competence = "locus", Trust.INTERNAL, {"factual": 0.9}

        def search(self, query, limit=5):
            return [Result(id="a", text="a", score=1.0, origin="docs/a")]

    def resolve(principal):
        raise RuntimeError("secret path /srv/tenants/globex.yaml")

    for start, path in ((serve_background, "/recall"),
                        (serve_streaming_background, "/recall/stream")):
        router = Router({"locus": Leaky()}, tenants=resolve)
        httpd, port = start(router, auth=_auth())
        try:
            status, _, body = call(port, "POST", path, {"query": "q"}, token=ACME)
        finally:
            httpd.shutdown()
            httpd.server_close()
            router.close()
        assert status == 500
        assert body == {"error": "internal error", "type": "TenantConfigError"}


# ── tenants over HTTP ────────────────────────────────────────────────────


def _policy(**tiers):
    return TrustPolicy(rules=[TrustRule(f"{prefix}/*", Trust(tier))
                              for prefix, tier in tiers.items()])


class Wiki(Brain):
    name, trust, competence = "locus", Trust.SHARED, {"factual": 0.9}

    def search(self, query, limit=5):
        return [Result(id="w", text="onboarding guide", score=9.0, origin="wiki/onboarding")]


@pytest.mark.parametrize("start, path", [(serve_background, "/recall"),
                                         (serve_streaming_background, "/recall/stream")])
def test_each_token_gets_its_own_tenants_policy_and_cannot_borrow_anothers(start, path):
    router = Router({"locus": Wiki()}, tenants={
        "acme": TenantConfig(trust_policy=_policy(wiki="internal")),  # too strict for the brain
        "globex": TenantConfig(trust_policy=_policy(wiki="shared")),
    })
    httpd, port = start(router, auth=_auth())

    def origins(token, **extra):
        status, _, body = call(port, "POST", path, {"query": "onboarding", **extra}, token=token)
        if status != 200:
            return status
        if path == "/recall":
            return [r["origin"] for r in body["results"]]
        events = parse_sse(body.splitlines())
        return [r["origin"] for r in events[0]["data"]["results"]]

    try:
        assert origins(ACME) == []
        assert origins(GLOBEX) == ["wiki/onboarding"]
        # acme cannot get globex's more permissive policy by asking for it.
        assert origins(ACME, principal="globex") == 403
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


def test_authorizer_denial_is_403_with_auth_off_too():
    router = Router({"locus": LocusBrain()}, authorizer=deny_force_modes)
    httpd, port = serve_background(router)
    try:
        status, _, body = call(port, "POST", "/recall", {"query": "q", "gate": "force_fanout"})
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()
    assert status == 403 and "force_fanout" in body["error"]


# ── robustness ───────────────────────────────────────────────────────────


def test_a_silent_client_does_not_block_the_others(served):
    # One thread per connection. With a single-threaded server, a client that
    # connects and sends nothing stalled every other request, /health included.
    import socket
    port, path, _ = served
    idle = [socket.create_connection(("127.0.0.1", port), timeout=5) for _ in range(3)]
    half = socket.create_connection(("127.0.0.1", port), timeout=5)
    half.sendall(b"POST " + path.encode() + b" HTTP/1.1\r\nHost: x\r\n")  # never finishes
    try:
        assert call(port, "GET", "/health")[0] == 200
        assert call(port, "POST", path, {"query": "Alice"}, token=ACME)[0] == 200
    finally:
        for sock in idle + [half]:
            sock.close()


def test_number_too_long_for_python_is_a_400_not_a_dropped_connection(served):
    port, path, _ = served
    raw = b'{"query": "q", "limit": ' + b"9" * 5000 + b"}"
    status, _, body = call(port, "POST", path, raw=raw, token=ACME)
    assert status == 400 and "bad json" in body["error"]
    deep = b"[" * 100_000 + b"]" * 100_000
    assert call(port, "POST", path, raw=deep, token=ACME)[0] == 400


def test_text_that_cannot_be_encoded_is_a_400(served):
    port, path, _ = served
    raw = b'{"query": "\\ud800"}'  # a lone surrogate, legal in JSON
    status, _, body = call(port, "POST", path, raw=raw, token=ACME)
    assert status == 400 and "query" in body["error"]
    raw = b'{"query": "q", "principal": "\\udfff"}'
    assert call(port, "POST", path, raw=raw, token=ACME)[0] == 400


def test_http_09_request_does_not_crash_the_handler(served):
    # No headers at all: must be refused, and the server must keep serving.
    port, _, _ = served
    answer = raw_exchange(port, b"GET /tools\r\n\r\n")
    assert b"missing or invalid bearer token" in answer
    assert call(port, "GET", "/tools", token=ACME)[0] == 200


def test_refused_request_with_a_small_body_still_gets_its_answer(served):
    # The body is read and dropped so the client is not cut off mid-send.
    port, path, _ = served
    body = {"query": "q", "pad": "x" * 40_000}
    for _ in range(5):
        status, headers, answer = call(port, "POST", path, body)  # no token
        assert status == 401 and answer == {"error": "missing or invalid bearer token"}


# ── what an operator can see ─────────────────────────────────────────────


def test_rejections_are_counted_and_logged_without_the_token(served, caplog):
    import logging
    port, path, _ = served
    caplog.set_level(logging.WARNING, logger="cortex.server")
    call(port, "POST", path, {"query": "q"}, token="wrong-token-0123456789")
    call(port, "POST", path, {"query": "q", "principal": "globex"}, token=ACME)
    call(port, "POST", path, {"query": ""}, token=ACME)
    call(port, "POST", path, {"query": "q"}, token=ACME)
    call(port, "GET", "/no/such/" + "x" * 50)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert f"'POST' {path} -> 401" in text and f"'POST' {path} -> 403" in text
    assert f"'POST' {path} -> 400" in text and "principal=acme" in text
    assert "wrong-token" not in text and ACME not in text
    status, _, metrics = call(port, "GET", "/metrics", token=OPS)
    assert status == 200
    for code in (401, 403, 400, 200):
        assert f'cortex_http_responses_total{{route="{path}",code="{code}"}}' in metrics
    # Unknown paths share one label: an outsider cannot mint metric series.
    assert 'route="other",code="404"' in metrics and "no/such" not in metrics


def test_internal_error_text_goes_to_the_log_not_to_the_client(caplog):
    import logging

    def resolve(principal):
        raise RuntimeError("secret path /srv/tenants/globex.yaml")

    router = Router({"locus": LocusBrain()}, tenants=resolve)
    httpd, port = serve_background(router, auth=_auth())
    caplog.set_level(logging.ERROR, logger="cortex.server")
    try:
        status, _, body = call(port, "POST", "/recall", {"query": "q"}, token=ACME)
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()
    assert status == 500 and "secret path" not in json.dumps(body)
    logged = "\n".join(str(r.exc_info[1].__cause__) for r in caplog.records if r.exc_info)
    assert "secret path /srv/tenants/globex.yaml" in logged
    assert any("principal=acme" in r.getMessage() for r in caplog.records)


def test_both_endpoints_report_who_the_call_ran_as_and_how_results_were_classed(served):
    port, path, _ = served
    status, _, body = call(port, "POST", path, {"query": "Alice"}, token=ACME)
    assert status == 200
    payload = body if path == "/recall" else parse_sse(body.splitlines())[0]["data"]
    assert payload["principal"] == "acme"
    assert 0.0 <= payload["gate_signal"] <= 1.0 and "raw_confidence" in payload
    assert payload["results"] and all(r["trust"] == "internal" for r in payload["results"])


def test_tool_schema_states_the_limits():
    from cortex.interfaces.mcp_server import tool_schema
    props = tool_schema()["input_schema"]["properties"]
    assert props["limit"]["maximum"] == MAX_LIMIT and props["limit"]["minimum"] == 1
    assert "deadline_ms" in props and "principal" not in props


def test_oversized_body_from_a_served_caller_is_read_so_the_client_sees_the_413(served):
    # A client that is half-way through sending two megabytes when the server
    # hangs up sees a broken pipe, not the status.
    port, path, _ = served
    big = json.dumps({"query": "q", "pad": "x" * (2 * MAX_BODY_BYTES)}).encode()
    for _ in range(3):
        status, _, body = call(port, "POST", path, raw=big, token=ACME)
        assert status == 413 and "larger than" in body["error"]


def test_recall_passes_the_deadline_through(served):
    port, path, events = served
    status, _, _ = call(port, "POST", path, {"query": "Alice", "deadline_ms": 0.000001},
                        token=ACME)
    assert status == 200
    assert events.events[0]["brain_outcomes"][0]["status"] == "timeout"
    call(port, "POST", path, {"query": "Alice", "deadline_ms": 5000}, token=ACME)
    assert events.events[-1]["brain_outcomes"][0]["status"] == "ok"


def test_stream_error_frame_names_the_failure_and_nothing_else(monkeypatch):
    router = Router({"locus": LocusBrain(), "ompa": LocusBrain()})

    def boom(*args, **kwargs):
        raise RuntimeError("secret detail about tenant globex")

    monkeypatch.setattr(router, "_upgrade_in_background", boom)
    httpd, port = serve_streaming_background(router, auth=_auth())
    try:
        status, _, body = call(port, "POST", "/recall/stream",
                               {"query": "Alice", "gate": "force_fanout"}, token=ACME)
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()
    events = parse_sse(body.splitlines())
    errors = [e["data"] for e in events if e["event"] == "error"]
    assert status == 200 and errors == [{"error": "internal error", "type": "RuntimeError"}]
    assert "secret detail" not in body


@pytest.mark.parametrize("which", ["serve", "serve_streaming"])
def test_blocking_serve_functions_pass_auth_and_metrics_through(which, monkeypatch):
    import cortex.server
    import cortex.streaming_server
    seen = {}

    def fake_forever(self, *args, **kwargs):
        handler = self.RequestHandlerClass
        seen.update(auth=handler.auth, metrics=handler.metrics, router=handler.router)

    monkeypatch.setattr(cortex.server.CortexServer, "serve_forever", fake_forever)
    serve = getattr(cortex.server, which, None) or getattr(cortex.streaming_server, which)
    router, auth, metrics = Router({"locus": LocusBrain()}), _auth(), PrometheusTelemetry()
    serve(router, port=0, auth=auth, metrics=metrics)
    router.close()
    assert seen == {"auth": auth, "metrics": metrics, "router": router}


def test_the_servers_own_refusals_are_json_and_counted_too(served):
    # An unsupported method or a malformed request line is answered by the
    # http.server base class. Same shape, same counter.
    port, path, _ = served
    status, headers, body = call(port, "PUT", path, {"query": "q"}, token=ACME)
    assert status == 501 and "error" in body and headers["Content-Type"] == "application/json"
    # A version the server cannot parse. Whether a status line precedes the
    # body depends on the Python version; the body and the count do not.
    answer = raw_exchange(port, b"GET /health HTTP/9.9\r\n\r\n").decode()
    assert answer.rstrip().endswith('{"error": "Invalid HTTP version"}')
    _, _, metrics = call(port, "GET", "/metrics", token=OPS)
    assert f'route="{path}",code="501"' in metrics and 'code="505"' in metrics


def test_401_does_not_wait_for_a_body_the_client_announced(served):
    # The answer goes out before anything is read. A small announced body
    # that never arrives must not delay it.
    import time
    port, path, _ = served
    start = time.monotonic()
    status, body = headers_only(port, "POST", path, content_length=2000)
    assert status == 401 and time.monotonic() - start < 2.0


def test_a_client_that_trickles_after_being_refused_is_cut_off(served, monkeypatch):
    # The drain has a deadline, not an idle timeout: one byte now and then
    # must not keep the thread.
    import socket
    import time

    import cortex.server
    monkeypatch.setattr(cortex.server, "_DRAIN_TIMEOUT_S", 0.5)
    port, path, _ = served
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: 50000\r\n\r\n".encode())
        assert b" 401 " in sock.recv(4096)
        start = time.monotonic()
        closed = False
        while time.monotonic() - start < 4.0:
            try:
                sock.sendall(b"x")
                sock.settimeout(0.1)
                if sock.recv(4096) == b"":
                    closed = True
                    break
            except TimeoutError:
                continue
            except OSError:
                closed = True
                break
        assert closed and time.monotonic() - start < 3.0


def test_a_silent_connection_is_dropped_after_the_socket_timeout(monkeypatch):
    import socket
    import time

    from cortex.server import SOCKET_TIMEOUT_S, CortexHandler, CortexServer
    assert CortexHandler.timeout == SOCKET_TIMEOUT_S == 30
    assert CortexServer.daemon_threads and CortexServer.request_queue_size >= 64
    monkeypatch.setattr(CortexHandler, "timeout", 0.3)
    router = Router({"locus": LocusBrain()})
    httpd, port = serve_background(router)
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            start = time.monotonic()
            assert sock.recv(4096) == b""  # the server hung up; nothing was sent
            assert time.monotonic() - start < 3.0
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


def test_refusals_after_authentication_are_logged_with_the_principal(served, caplog):
    import logging
    port, path, _ = served
    caplog.set_level(logging.WARNING, logger="cortex.server")
    headers_only(port, "POST", path, MAX_BODY_BYTES + 1, token=ACME)
    call(port, "POST", path, raw=b"{not json", token=ACME)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "-> 413" in text and "-> 400" in text
    assert text.count("principal=acme") == 2
