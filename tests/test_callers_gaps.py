"""Gaps in tests/test_caller_limits.py found by mutating the per-caller limits
(`CallerLimits`, `RoutedLimiter`, `RoutedInFlight`, `[server.callers.<name>]`).
The two xfail(strict) tests record real defects at 1fe49e0: remove the marker
when they are fixed."""
import argparse
import http.client
import json
import textwrap
import threading

import pytest

from cortex import Router, TokenAuth
from cortex.adapters.locus import LocusBrain
from cortex.config import ConfigError, load, parse, problems, server_lines
from cortex.limits import (CallerLimits, InFlight, RateLimiter, RoutedInFlight, RoutedLimiter,
                           ServerLimits)
from cortex.server import CortexServer, _bound_handler

DEMO = '[brains.locus]\nkind = "demo-locus"\n'
P = lambda n: ("principal", n)   # noqa: E731
A = lambda n: ("address", n)     # noqa: E731


def plan(tmp_path, server):
    path = tmp_path / "c.toml"
    path.write_text(DEMO + textwrap.dedent(server))
    return parse(path)


class Stub:
    """A limiter that says only what the router asks of it."""
    def __init__(self, n=0, evicted=0):
        self.n, self.evicted_active, self.calls = n, evicted, []

    def __len__(self):
        return self.n

    def allow(self, key, cost=1):
        self.calls.append(key)
        return True, 0.0


# ── routing: only ("principal", name) reaches an override ────────────────


@pytest.mark.parametrize("key", [A("vip"), ("principal", "vip", 1), ("principal",), "vip",
                                 ("vip", "principal"), ("Principal", "vip"), ("principal", "VIP"),
                                 ("principal", "vip "), None])
def test_only_the_principal_tuple_reaches_an_override(key):
    default, vip = Stub(), Stub()
    RoutedLimiter(default, {"vip": vip}).allow(key)
    assert default.calls == [key] and vip.calls == []
    d, v = InFlight(1), InFlight(5)
    gate = RoutedInFlight(d, {"vip": v})
    assert gate.acquire(key) and not gate.acquire(key)          # the default's limit of 1
    assert d.running(key) == 1 and v.running(key) == 0
    gate.release(key)
    assert d.running(key) == 0


def test_the_principal_key_reaches_exactly_its_own_override():
    default, vip, ops = Stub(), Stub(), Stub()
    router = RoutedLimiter(default, {"vip": vip, "ops": ops})
    router.allow(P("vip")), router.allow(P("ops")), router.allow(P("other"))
    assert (vip.calls, ops.calls, default.calls) == ([P("vip")], [P("ops")], [P("other")])


def test_a_principal_named_like_an_address_is_not_that_address():
    limits = ServerLimits(rate_limit_per_s=0.001, rate_limit_burst=1, max_inflight_per_caller=1,
                          callers={"10.0.0.1": CallerLimits(rate_limit_per_s=0,
                                                            max_inflight_per_caller=0)})
    limiter, gate = limits.limiter(), limits.inflight()
    assert all(limiter.allow(P("10.0.0.1"))[0] for _ in range(20))          # the override
    assert [limiter.allow(A("10.0.0.1"))[0] for _ in range(2)] == [True, False]   # the address
    assert all(gate.acquire(P("10.0.0.1")) for _ in range(5))
    assert gate.acquire(A("10.0.0.1")) and not gate.acquire(A("10.0.0.1"))


def test_one_override_does_not_leak_into_another_principal_or_the_default():
    limits = ServerLimits(rate_limit_per_s=0.001, rate_limit_burst=1, callers={
        "a": CallerLimits(rate_limit_per_s=0.001, rate_limit_burst=2),
        "b": CallerLimits(rate_limit_per_s=0.001, rate_limit_burst=3)})
    limiter = limits.limiter()
    allowed = lambda n: sum(limiter.allow(P(n))[0] for _ in range(6))  # noqa: E731
    assert (allowed("a"), allowed("b"), allowed("c")) == (2, 3, 1)


# ── what an override inherits ────────────────────────────────────────────


def test_a_rate_without_a_burst_gets_the_default_burst_not_the_servers():
    limits = ServerLimits(rate_limit_per_s=1, rate_limit_burst=50,
                          callers={"vip": CallerLimits(rate_limit_per_s=3)})
    assert limits.limiter()._overrides["vip"].burst == max(5.0, 2 * 3)
    assert limits.limiter()._overrides["vip"].per_s == 3.0
    assert limits.limiter()._default.burst == 50.0


def test_a_burst_alone_keeps_the_servers_rate_and_its_own_burst():
    limits = ServerLimits(rate_limit_per_s=7, rate_limit_burst=50,
                          callers={"vip": CallerLimits(rate_limit_burst=9)})
    own = limits.limiter()._overrides["vip"]
    assert (own.per_s, own.burst) == (7.0, 9.0)


def test_a_caller_with_only_an_inflight_limit_keeps_the_servers_rate_limit():
    limits = ServerLimits(rate_limit_per_s=0.001, rate_limit_burst=1,
                          callers={"vip": CallerLimits(max_inflight_per_caller=2)})
    limiter = limits.limiter()
    assert isinstance(limiter, RateLimiter)                     # nothing to route
    assert [limiter.allow(P("vip"))[0] for _ in range(2)] == [True, False]
    gate = limits.inflight()
    assert [gate.acquire(P("vip")) for _ in range(3)] == [True, True, False]
    assert all(gate.acquire(P("x")) for _ in range(50))         # server-wide inflight is 0


def test_a_caller_with_only_a_rate_keeps_the_servers_inflight_limit():
    limits = ServerLimits(max_inflight_per_caller=1,
                          callers={"vip": CallerLimits(rate_limit_per_s=5)})
    gate = limits.inflight()
    assert isinstance(gate, InFlight)
    assert gate.acquire(P("vip")) and not gate.acquire(P("vip"))


def test_a_server_wide_none_with_an_inflight_override_limits_only_that_caller():
    limits = ServerLimits(callers={"vip": CallerLimits(max_inflight_per_caller=1)})
    gate = limits.inflight()
    assert limits.limiter() is None
    assert gate.acquire(P("vip")) and not gate.acquire(P("vip"))
    assert all(gate.acquire(P("o")) for _ in range(30)) and gate.running(P("o")) == 0
    gate.release(P("o"))                                         # never acquired: harmless
    assert gate.running(P("vip")) == 1


def test_zero_rate_with_an_inflight_limit_limits_only_the_inflight():
    limits = ServerLimits(rate_limit_per_s=0.001, rate_limit_burst=1,
                          callers={"ops": CallerLimits(rate_limit_per_s=0,
                                                       max_inflight_per_caller=1)})
    limiter, gate = limits.limiter(), limits.inflight()
    assert all(limiter.allow(P("ops"))[0] for _ in range(20))
    assert gate.acquire(P("ops")) and not gate.acquire(P("ops"))


def test_two_callers_with_overrides_are_counted_apart():
    limits = ServerLimits(callers={"a": CallerLimits(max_inflight_per_caller=1),
                                   "b": CallerLimits(max_inflight_per_caller=1)})
    gate = limits.inflight()
    assert gate.acquire(P("a")) and gate.acquire(P("b"))
    gate.release(P("a"))
    assert gate.running(P("a")) == 0 and gate.running(P("b")) == 1


def test_a_release_goes_to_the_object_that_acquire_used():
    d, v = InFlight(1), InFlight(1)
    gate = RoutedInFlight(d, {"vip": v})
    assert gate.acquire(P("vip")) and gate.acquire(P("x"))
    assert (v.running(P("vip")), d.running(P("x"))) == (1, 1)
    gate.release(P("vip"))
    assert (v.running(P("vip")), d.running(P("x")), gate.running(P("vip"))) == (0, 1, 0)
    gate.release(P("x"))
    assert d.running(P("x")) == 0 and not d._running and not v._running


def test_a_gate_with_no_default_and_no_override_never_refuses():
    gate = RoutedInFlight(None, {"vip": InFlight(1)})
    assert all(gate.acquire(P("x")) for _ in range(5)) and gate.running(P("x")) == 0
    gate.release(P("x"))
    assert RoutedLimiter(None, {}).allow(P("x")) == (True, 0.0)


# ── gauges and sizing ────────────────────────────────────────────────────


def test_len_and_evictions_add_up_over_every_limiter():
    router = RoutedLimiter(Stub(2, 1), {"a": Stub(3, 10), "b": None, "c": Stub(4, 100)})
    assert len(router) == 9 and router.evicted_active == 111
    assert len(RoutedLimiter(None, {"a": None})) == 0
    assert RoutedLimiter(None, {"a": None}).evicted_active == 0


def test_len_counts_the_buckets_that_requests_made():
    limits = ServerLimits(rate_limit_per_s=1, callers={"vip": CallerLimits(rate_limit_per_s=2)})
    limiter = limits.limiter()
    for key in (P("vip"), P("a"), P("b"), A("1.1.1.1")):
        limiter.allow(key)
    assert len(limiter) == 4


def test_evictions_of_the_default_are_seen_through_the_router():
    default = RateLimiter(1, 1, max_keys=1)
    router = RoutedLimiter(default, {"vip": RateLimiter(1, 1)})
    router.allow(P("a")), router.allow(P("b"))
    assert router.evicted_active == 1 and len(router) == 1


def test_the_default_table_has_room_for_every_token_and_override_buckets_stay_small():
    limits = ServerLimits(rate_limit_per_s=1, callers={"vip": CallerLimits(rate_limit_per_s=2)})
    limiter = limits.limiter(20_000)
    assert limiter._default.max_keys >= 40_000
    limiter.ensure_keys(30_000)                         # a bigger tokens file, after the fact
    assert limiter._default.max_keys >= 60_000
    assert limiter._overrides["vip"].max_keys == 10_000


def test_ensure_keys_with_no_default_is_harmless():
    limiter = ServerLimits(callers={"vip": CallerLimits(rate_limit_per_s=2)}).limiter(5)
    limiter.ensure_keys(100)
    assert isinstance(limiter, RoutedLimiter) and limiter._default is None


# ── what is built ────────────────────────────────────────────────────────


def test_no_overrides_that_change_anything_gives_the_plain_objects():
    limits = ServerLimits(rate_limit_per_s=1, max_inflight_per_caller=1,
                          callers={"x": CallerLimits(), "y": CallerLimits()})
    assert type(limits.limiter()) is RateLimiter and type(limits.inflight()) is InFlight
    only = ServerLimits(callers={"x": CallerLimits()})
    assert only.limiter() is None and only.inflight() is None


def test_every_call_builds_fresh_tables():
    limits = ServerLimits(rate_limit_per_s=0.001, rate_limit_burst=1,
                          callers={"vip": CallerLimits(rate_limit_per_s=0.001, rate_limit_burst=1)})
    first, second = limits.limiter(), limits.limiter()
    assert first.allow(P("vip"))[0] and not first.allow(P("vip"))[0]
    assert second.allow(P("vip"))[0]


def test_a_burst_alone_with_a_zero_rate_server_side_is_refused_at_build():
    with pytest.raises(ValueError, match="needs a rate"):
        ServerLimits(callers={"a": CallerLimits(rate_limit_burst=2),
                              "b": CallerLimits(rate_limit_per_s=1)}).limiter()


@pytest.mark.parametrize("kwargs", [{"rate_limit_per_s": 100_001}, {"rate_limit_per_s": float("nan")},
                                    {"rate_limit_per_s": float("inf")}, {"rate_limit_per_s": "1"},
                                    {"rate_limit_per_s": 1, "rate_limit_burst": 1_000_001},
                                    {"rate_limit_per_s": 1, "rate_limit_burst": float("inf")},
                                    {"rate_limit_per_s": 1, "rate_limit_burst": float("nan")},
                                    {"rate_limit_per_s": 1, "rate_limit_burst": True},
                                    {"rate_limit_burst": 0}, {"rate_limit_burst": 1_000_001},
                                    {"rate_limit_burst": float("nan")},
                                    {"max_inflight_per_caller": 1_000_001},
                                    {"max_inflight_per_caller": 2.0}, {"max_inflight_per_caller": "1"},
                                    {"max_inflight_per_caller": False}])
def test_caller_limits_refuse_these(kwargs):
    with pytest.raises(ValueError):
        CallerLimits(**kwargs)


@pytest.mark.parametrize("kwargs", [{"rate_limit_per_s": 0}, {"rate_limit_per_s": 0.0},
                                    {"rate_limit_per_s": 1e-9}, {"rate_limit_per_s": 100_000},
                                    {"rate_limit_burst": 1}, {"rate_limit_burst": 1_000_000},
                                    {"max_inflight_per_caller": 0},
                                    {"max_inflight_per_caller": 1_000_000}])
def test_caller_limits_accept_these(kwargs):
    CallerLimits(**kwargs)


@pytest.mark.parametrize("callers", [{1: CallerLimits()}, {"a": None}, {"a": {"rate_limit_per_s": 1}},
                                     {"a": CallerLimits(), "b": 3}])
def test_server_limits_refuse_malformed_callers(callers):
    with pytest.raises(ValueError):
        ServerLimits(callers=callers)


def test_a_boolean_rate_is_not_zero():
    with pytest.raises(ValueError):
        CallerLimits(rate_limit_per_s=False)


# ── the config ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("body, needle", [
    ("rate_limit_per_s = true", "rate_limit_per_s"),
    ('rate_limit_per_s = "1"', "rate_limit_per_s"),
    ("rate_limit_per_s = 100001", "rate_limit_per_s"),
    ("rate_limit_per_s = nan", "rate_limit_per_s"),
    ("rate_limit_per_s = inf", "rate_limit_per_s"),
    ("rate_limit_per_s = 1\nrate_limit_burst = 1000001", "rate_limit_burst"),
    ("rate_limit_per_s = 1\nrate_limit_burst = 0.5", "rate_limit_burst"),
    ("rate_limit_per_s = 1\nrate_limit_burst = true", "rate_limit_burst"),
    ("max_inflight_per_caller = 2.0", "max_inflight_per_caller"),
    ("max_inflight_per_caller = true", "max_inflight_per_caller"),
    ("max_inflight_per_caller = -1", "max_inflight_per_caller"),
    ("max_inflight_per_caller = 1000001", "max_inflight_per_caller"),
    ('max_inflight_per_caller = "3"', "max_inflight_per_caller"),
    ("max_inflight_per_calller = 3", "did you mean"),
    ("rate_limit_per_s = 1\nrate_limt_burst = 3", "did you mean"),
    ("rate_limit_per_s = 1\n[server.callers.ops.deeper]\nx = 1", "deeper"),
])
def test_a_wrong_caller_value_is_refused_naming_the_table(tmp_path, body, needle):
    with pytest.raises(ConfigError) as info:
        plan(tmp_path, f"[server.callers.ops]\n{body}\n")
    assert needle in str(info.value) and "ops" in str(info.value)


@pytest.mark.parametrize("text", ["callers = 5", 'callers = "x"', "callers = []",
                                  "callers = [{ops = 1}]", "callers = true"])
def test_server_callers_must_be_a_table(tmp_path, text):
    with pytest.raises(ConfigError, match="must be a table"):
        plan(tmp_path, f"[server]\n{text}\n")


@pytest.mark.parametrize("value", ["5", '"x"', "true", "[1]", "1.5"])
def test_each_caller_must_be_a_table(tmp_path, value):
    with pytest.raises(ConfigError, match="must be a table"):
        plan(tmp_path, f"[server]\ncallers = {{ops = {value}}}\n")


def test_a_second_table_for_the_same_principal_is_a_toml_error(tmp_path):
    with pytest.raises(ConfigError, match="twice"):
        plan(tmp_path, '[server.callers.ops]\nrate_limit_per_s = 1\n'
                       '[server.callers."ops"]\nrate_limit_per_s = 2\n')


@pytest.mark.parametrize("name", ['""', '"a b"', '" a"', '"a\\tb"', '"' + "x" * 201 + '"'])
def test_odd_principal_names_are_refused(tmp_path, name):
    with pytest.raises(ConfigError, match="principal"):
        plan(tmp_path, f"[server.callers.{name}]\nrate_limit_per_s = 1\n")


@pytest.mark.parametrize("name", ['"a.b"', '"Ops"', '"10.0.0.1"', '"::1"', '"a-b_c"', '"é"'])
def test_odd_but_legal_principal_names_are_kept_as_written(tmp_path, name):
    p = plan(tmp_path, f"[server.callers.{name}]\nrate_limit_per_s = 1\n")
    assert list(p.limits.callers) == [name.strip('"')]


def test_integers_are_read_as_numbers_and_floats_are_not_integers(tmp_path):
    p = plan(tmp_path, "[server.callers.ops]\nrate_limit_per_s = 3\nrate_limit_burst = 4\n"
                       "max_inflight_per_caller = 5\n")
    own = p.limits.callers["ops"]
    assert (own.rate_limit_per_s, own.rate_limit_burst, own.max_inflight_per_caller) == (3.0, 4.0, 5)
    assert isinstance(own.max_inflight_per_caller, int)


def test_the_servers_own_keys_still_work_beside_callers(tmp_path):
    p = plan(tmp_path, "[server]\nmax_connections = 9\nrate_limit_per_s = 2\nrate_limit_burst = 7\n"
                       "max_inflight_per_caller = 3\n[server.callers.ops]\nrate_limit_per_s = 0\n")
    limits = p.limits
    assert (limits.max_connections, limits.rate_limit_per_s, limits.rate_limit_burst,
            limits.max_inflight_per_caller) == (9, 2.0, 7.0, 3)
    assert set(limits.callers) == {"ops"}


def test_a_burst_with_no_rate_names_the_caller(tmp_path):
    with pytest.raises(ConfigError, match=r"server\.callers\.vip"):
        plan(tmp_path, "[server.callers.vip]\nrate_limit_burst = 5\n")


def test_an_unknown_key_in_server_is_still_refused_with_callers_present(tmp_path):
    with pytest.raises(ConfigError, match="did you mean"):
        plan(tmp_path, "[server]\nmax_inflight_per_calller = 1\n[server.callers.ops]\n"
                       "rate_limit_per_s = 1\n")


# ── problems() ───────────────────────────────────────────────────────────


def deployment(tmp_path, text):
    path = tmp_path / "c.toml"
    path.write_text(DEMO + textwrap.dedent(text))
    return load(path)


def test_the_warning_names_every_untokened_principal_sorted_and_only_those(tmp_path):
    d = deployment(tmp_path, "[server.callers.zed]\nrate_limit_per_s = 1\n"
                             "[server.callers.ops]\nrate_limit_per_s = 1\n"
                             "[server.callers.amy]\nrate_limit_per_s = 1\n")
    try:
        d.auth = TokenAuth({"ops": "ops-token-0123456789abcdef"})
        line = [x for x in problems(d) if "no token" in x]
        assert len(line) == 1 and "['amy', 'zed']" in line[0] and "ops" not in line[0]
        d.auth = TokenAuth({"ops": "ops-token-0123456789abcdef", "amy": "amy-token-0123456789abcdef",
                            "zed": "zed-token-0123456789abcdef"})
        assert not any("no token" in x for x in problems(d))
    finally:
        d.close()


def test_a_principal_differing_only_in_case_is_not_the_one_with_a_token(tmp_path):
    d = deployment(tmp_path, "[server.callers.Ops]\nrate_limit_per_s = 1\n")
    try:
        d.auth = TokenAuth({"ops": "ops-token-0123456789abcdef"})
        assert any("no token" in x and "Ops" in x for x in problems(d))
    finally:
        d.close()


def test_a_caller_rate_with_no_tokens_gets_the_address_warning(tmp_path):
    d = deployment(tmp_path, "[server.callers.ops]\nrate_limit_per_s = 5\n")
    try:
        assert any("limits by client address" in x for x in problems(d))
    finally:
        d.close()


def test_a_zero_caller_rate_alone_needs_no_address_warning(tmp_path):
    d = deployment(tmp_path, "[server.callers.ops]\nrate_limit_per_s = 0\n")
    try:
        assert not any("limits by client address" in x for x in problems(d))
    finally:
        d.close()


def test_no_callers_no_new_warnings(tmp_path):
    d = deployment(tmp_path, "[server]\nrate_limit_per_s = 1\n")
    try:
        d.auth = TokenAuth({"ops": "ops-token-0123456789abcdef"})
        assert not any("no token" in x for x in problems(d))
        d.auth = None
        assert sum("limits by client address" in x for x in problems(d)) == 1
    finally:
        d.close()


# ── server.py: the key a request is limited by ───────────────────────────


def _handler(limits, auth=None):
    router = Router({"locus": LocusBrain()})
    return router, _bound_handler(router, None, auth, limits=limits)


def _instance(cls, address="203.0.113.9"):
    h = object.__new__(cls)
    h.client_address = (address, 1234)
    h._inflight_key = None
    h.limit_log = None
    return h


def test_the_handler_keys_a_principal_and_an_address_apart():
    router, cls = _handler(ServerLimits())
    try:
        h = _instance(cls, "2001:db8::1")
        assert h._rate_limit_key("alice") == ("principal", "alice")
        assert h._rate_limit_key("alice") != h._rate_limit_key("Alice")
        assert h._rate_limit_key(None) == ("address", "2001:db8::/64")
        assert h._rate_limit_key("2001:db8::") == ("principal", "2001:db8::")
    finally:
        router.close()


def test_the_inflight_place_is_given_back_to_the_gate_it_came_from():
    limits = ServerLimits(max_inflight_per_caller=1,
                          callers={"big": CallerLimits(max_inflight_per_caller=2),
                                   "free": CallerLimits(max_inflight_per_caller=0)})
    router, cls = _handler(limits, TokenAuth({"big": "big-token-0123456789abcdef"}))
    try:
        refused = []
        mk = lambda: _instance(cls)  # noqa: E731
        hs = [mk() for _ in range(4)]
        for h in hs:
            h._refused_by_limit = lambda *a, **k: refused.append(a[3])
        assert [h._charge("big") for h in hs[:3]] == [True, True, False]
        assert cls.inflight.running(("principal", "big")) == 2
        hs[0]._leave_inflight()
        assert cls.inflight.running(("principal", "big")) == 1
        assert hs[3]._charge("big")
        assert hs[3]._charge("small") is True           # already holds a place: no second
        hs[3]._leave_inflight()
        free = [mk() for _ in range(10)]
        assert all(h._charge("free") for h in free)
        for h in free:
            h._leave_inflight()
        assert cls.inflight.running(("principal", "free")) == 0
        assert refused == ["concurrency"]
    finally:
        router.close()


def test_a_principal_named_like_the_clients_address_is_not_limited_as_that_address():
    limits = ServerLimits(rate_limit_per_s=0.001, rate_limit_burst=1,
                          callers={"127.0.0.1": CallerLimits(rate_limit_per_s=0)})
    router = Router({"locus": LocusBrain()})
    handler = _bound_handler(router, None, TokenAuth({"127.0.0.1": "a" * 24, "other": "b" * 24}),
                             limits=limits)
    httpd = CortexServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02},
                     daemon=True).start()
    port = httpd.server_address[1]

    def call(token):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("POST", "/recall", body=json.dumps({"query": "Alice"}),
                         headers={"Authorization": f"Bearer {token}",
                                  "Content-Type": "application/json"})
            r = conn.getresponse()
            r.read()
            return r.status
        finally:
            conn.close()

    try:
        assert [call("a" * 24) for _ in range(4)] == [200] * 4
        assert [call("b" * 24) for _ in range(3)] == [200, 429, 429]
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()


# ── `cortex serve` must keep what the config says (defects at 1fe49e0) ───


def _args(**kw):
    names = ("tokens_reload_s", "max_connections", "rate_limit_per_s", "max_inflight_per_caller",
             "rate_limit_burst")
    return argparse.Namespace(**{n: kw.get(n) for n in names})


def test_serve_keeps_the_callers_the_config_gave(tmp_path):
    from cortex.__main__ import _server_settings
    p = plan(tmp_path, "[server]\nrate_limit_per_s = 1\n"
                       "[server.callers.ops]\nrate_limit_per_s = 0\n")
    limits, _, error = _server_settings(_args(), p)
    assert error is None and set(limits.callers) == {"ops"}


def test_serve_flags_do_not_drop_the_callers(tmp_path):
    from cortex.__main__ import _server_settings
    p = plan(tmp_path, "[server.callers.ops]\nmax_inflight_per_caller = 9\n")
    limits, _, error = _server_settings(_args(max_inflight_per_caller=1, rate_limit_per_s=2.0), p)
    assert error is None and set(limits.callers) == {"ops"}


def test_the_banner_can_describe_limits_that_have_callers():
    limits = ServerLimits(rate_limit_per_s=1, callers={"ops": CallerLimits(rate_limit_per_s=0)})
    assert any("rate limit: 1" in line for line in server_lines(limits, 1.0))


def test_the_config_accepts_the_edges_of_every_range(tmp_path):
    p = plan(tmp_path, "[server.callers.a]\nrate_limit_per_s = 0\nmax_inflight_per_caller = 0\n"
                       "[server.callers.b]\nrate_limit_per_s = 100000\nrate_limit_burst = 1000000\n"
                       "max_inflight_per_caller = 1000000\n"
                       "[server.callers.c]\nrate_limit_per_s = 1\nrate_limit_burst = 1\n")
    assert p.limits.callers["a"] == CallerLimits(0.0, None, 0)
    assert p.limits.callers["b"] == CallerLimits(100000.0, 1000000.0, 1000000)
    assert p.limits.callers["c"] == CallerLimits(1.0, 1.0, None)
