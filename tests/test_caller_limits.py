"""Limits for one principal instead of the server's: `[server.callers.<name>]`
(`CallerLimits`), what it resolves to, and that it is applied over HTTP."""
import http.client
import json
import textwrap
import threading

import pytest

from cortex import Router, TokenAuth
from cortex.adapters.locus import LocusBrain
from cortex.config import ConfigError, load, parse, problems
from cortex.limits import CallerLimits, ServerLimits
from cortex.server import CortexServer, _bound_handler

ACME = "acme-token-0123456789abcdef"
OPS = "ops-token-0123456789abcdef"
DEMO = '[brains.locus]\nkind = "demo-locus"\n'


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def plan(tmp_path, server):
    path = tmp_path / "c.toml"
    path.write_text(DEMO + textwrap.dedent(server))
    return parse(path)


# ── resolving ────────────────────────────────────────────────────────────


def test_a_caller_with_its_own_rate_gets_its_own_bucket_and_others_the_servers():
    limits = ServerLimits(rate_limit_per_s=1, rate_limit_burst=2,
                          callers={"vip": CallerLimits(rate_limit_per_s=10, rate_limit_burst=5)})
    limiter = limits.limiter()
    assert [limiter.allow(("principal", "vip"))[0] for _ in range(5)] == [True] * 5
    assert not limiter.allow(("principal", "vip"))[0]
    assert [limiter.allow(("principal", "acme"))[0] for _ in range(3)] == [True, True, False]


def test_zero_means_no_limit_for_that_caller():
    limits = ServerLimits(rate_limit_per_s=0.01, rate_limit_burst=1,
                          callers={"ops": CallerLimits(rate_limit_per_s=0)})
    limiter = limits.limiter()
    assert all(limiter.allow(("principal", "ops"))[0] for _ in range(100))
    assert limiter.allow(("principal", "acme"))[0] and not limiter.allow(("principal", "acme"))[0]


def test_a_caller_override_works_with_no_server_wide_limit():
    limits = ServerLimits(callers={"vip": CallerLimits(rate_limit_per_s=0.001, rate_limit_burst=1)})
    limiter = limits.limiter()
    assert limiter.allow(("principal", "vip"))[0] and not limiter.allow(("principal", "vip"))[0]
    assert all(limiter.allow(("principal", "other"))[0] for _ in range(50))   # nobody else limited
    assert all(limiter.allow(("address", "1.2.3.4"))[0] for _ in range(50))


def test_a_burst_alone_takes_the_servers_rate():
    limits = ServerLimits(rate_limit_per_s=0.001,
                          callers={"vip": CallerLimits(rate_limit_burst=3)})
    limiter = limits.limiter()
    assert [limiter.allow(("principal", "vip"))[0] for _ in range(4)] == [True] * 3 + [False]


def test_a_burst_with_no_rate_anywhere_is_refused():
    with pytest.raises(ValueError, match="needs a rate"):
        ServerLimits(callers={"vip": CallerLimits(rate_limit_burst=3)}).limiter()


@pytest.mark.parametrize("kwargs", [{"rate_limit_per_s": -1}, {"rate_limit_burst": 0.5},
                                    {"rate_limit_per_s": 0, "rate_limit_burst": 5},
                                    {"max_inflight_per_caller": -1},
                                    {"max_inflight_per_caller": True}])
def test_caller_limits_are_validated(kwargs):
    with pytest.raises(ValueError):
        CallerLimits(**kwargs)


def test_callers_must_map_names_to_caller_limits():
    with pytest.raises(ValueError):
        ServerLimits(callers={"vip": 3})


def test_inflight_overrides():
    limits = ServerLimits(max_inflight_per_caller=1, callers={
        "big": CallerLimits(max_inflight_per_caller=3), "free": CallerLimits(max_inflight_per_caller=0)})
    gate = limits.inflight()
    key = lambda n: ("principal", n)  # noqa: E731
    assert gate.acquire(key("a")) and not gate.acquire(key("a"))
    assert [gate.acquire(key("big")) for _ in range(4)] == [True, True, True, False]
    assert all(gate.acquire(key("free")) for _ in range(20))
    gate.release(key("a"))
    assert gate.acquire(key("a")) and gate.running(key("big")) == 3


def test_without_overrides_the_plain_objects_are_used():
    from cortex.limits import InFlight, RateLimiter
    limits = ServerLimits(rate_limit_per_s=1, max_inflight_per_caller=2)
    assert isinstance(limits.limiter(), RateLimiter) and isinstance(limits.inflight(), InFlight)
    assert ServerLimits().limiter() is None and ServerLimits().inflight() is None


# ── the config ───────────────────────────────────────────────────────────


def test_the_config_reads_callers(tmp_path):
    p = plan(tmp_path, '''
        [server]
        rate_limit_per_s = 2
        [server.callers.ops]
        rate_limit_per_s = 0
        [server.callers.vip]
        rate_limit_per_s = 20
        rate_limit_burst = 40
        max_inflight_per_caller = 8
        ''')
    assert p.limits.callers == {"ops": CallerLimits(rate_limit_per_s=0),
                                "vip": CallerLimits(20.0, 40.0, 8)}


@pytest.mark.parametrize("text, needle", [
    ("[server.callers.ops]\nrate_limit_per_s = -1\n", "rate_limit_per_s"),
    ("[server.callers.ops]\nrate_limit_per_sec = 1\n", "did you mean 'rate_limit_per_s'"),
    ("[server.callers.ops]\nrate_limit_burst = 5\n", "needs a rate"),
    ("[server.callers.ops]\nrate_limit_per_s = 0\nrate_limit_burst = 5\n", "meaningless"),
    ('[server.callers]\nops = 5\n', "must be a table"),
    ('[server.callers."a b"]\nrate_limit_per_s = 1\n', "principal"),
])
def test_a_wrong_callers_table_names_what_is_wrong(tmp_path, text, needle):
    with pytest.raises(ConfigError) as info:
        plan(tmp_path, "[server]\n" + text if text.startswith("[server.callers") else text)
    assert needle in str(info.value)


def test_a_caller_with_no_token_is_a_warning(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(DEMO + "[server.callers.opps]\nrate_limit_per_s = 0\n")
    d = load(path)
    try:
        d.auth = TokenAuth({"ops": OPS})
        assert any("no token" in line and "opps" in line for line in problems(d))
        d.auth = TokenAuth({"opps": OPS})
        assert not any("no token" in line for line in problems(d))
    finally:
        d.close()


# ── over HTTP ────────────────────────────────────────────────────────────


def test_over_http_the_override_applies_to_that_principal_only():
    router = Router({"locus": LocusBrain()})
    limits = ServerLimits(rate_limit_per_s=0.001, rate_limit_burst=1,
                          callers={"ops": CallerLimits(rate_limit_per_s=0)})
    handler = _bound_handler(router, None, TokenAuth({"acme": ACME, "ops": OPS}), limits=limits)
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
        assert [call(ACME) for _ in range(3)] == [200, 429, 429]
        assert [call(OPS) for _ in range(5)] == [200] * 5
    finally:
        httpd.shutdown()
        httpd.server_close()
        router.close()
