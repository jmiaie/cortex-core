"""The `[server]` keys and `cortex serve` / `cortex check` flags for token
reload, rate limiting and the connection cap, and the pieces wired together:
a followed tokens file over a real server, with its metrics."""
import http.client
import json
import logging
import os
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from cortex import PrometheusTelemetry, Router, TenantConfig, TokenAuth
from cortex.adapters.locus import LocusBrain
from cortex.auth import new_token
from cortex.config import ConfigError, load, parse, problems, server_lines, summarize
from cortex.limits import ServerLimits
from cortex.server import follow_tokens, serve_background

ROOT = Path(__file__).resolve().parent.parent
DEMO = '''
[brains.locus]
kind = "demo-locus"
'''


def config(tmp_path, server=""):
    path = tmp_path / "cortex.toml"
    path.write_text(DEMO + textwrap.dedent(server))
    return path


def refused(tmp_path, server):
    with pytest.raises(ConfigError) as info:
        parse(config(tmp_path, server))
    return str(info.value)


# ── the keys ─────────────────────────────────────────────────────────────


def test_the_defaults_follow_the_tokens_file_and_cap_connections_and_do_not_rate_limit(tmp_path):
    plan = parse(config(tmp_path))
    assert plan.tokens_reload_s == 1.0
    assert plan.limits == ServerLimits(max_connections=256)


def test_the_keys_are_read(tmp_path):
    plan = parse(config(tmp_path, '''
        [server]
        tokens_reload_s = 0.5
        max_connections = 64
        rate_limit_per_s = 2.5
        rate_limit_burst = 10
        max_inflight_per_caller = 4
        '''))
    assert plan.tokens_reload_s == 0.5
    assert plan.limits == ServerLimits(64, 2.5, 10.0, 4)


def test_zero_turns_the_reload_and_the_cap_off(tmp_path):
    plan = parse(config(tmp_path, '[server]\ntokens_reload_s = 0\nmax_connections = 0\n'))
    assert plan.tokens_reload_s is None and plan.limits.max_connections == 0


@pytest.mark.parametrize("server, key", [
    ("tokens_reload_s = -1", "tokens_reload_s"),
    ("tokens_reload_s = 7200", "tokens_reload_s"),
    ('tokens_reload_s = "1"', "tokens_reload_s"),
    ("tokens_reload_s = true", "tokens_reload_s"),
    ("max_connections = -1", "max_connections"),
    ("max_connections = 2.5", "max_connections"),
    ("max_connections = 10000000", "max_connections"),
    ("max_inflight_per_caller = -1", "max_inflight_per_caller"),
    ("max_inflight_per_caller = 1.5", "max_inflight_per_caller"),
    ("rate_limit_per_s = 0", "rate_limit_per_s"),
    ("rate_limit_per_s = -2", "rate_limit_per_s"),
    ('rate_limit_per_s = "fast"', "rate_limit_per_s"),
    ("rate_limit_per_s = 1\nrate_limit_burst = 0.5", "rate_limit_burst"),
])
def test_a_wrong_value_names_its_key(tmp_path, server, key):
    assert key in refused(tmp_path, "[server]\n" + server + "\n")


def test_a_burst_without_a_rate_is_an_error_like_cache_size_without_ttl(tmp_path):
    assert "rate_limit_burst needs rate_limit_per_s" in refused(
        tmp_path, "[server]\nrate_limit_burst = 5\n")


def test_a_misspelt_key_is_still_caught_with_a_suggestion(tmp_path):
    message = refused(tmp_path, "[server]\nrate_limit_per_sec = 5\n")
    assert "did you mean 'rate_limit_per_s'" in message


def test_the_example_documents_every_new_key():
    text = (ROOT / "examples" / "cortex.toml").read_text()
    for key in ("tokens_reload_s", "max_connections", "rate_limit_per_s", "rate_limit_burst",
                "max_inflight_per_caller"):
        assert key in text
    parse(ROOT / "examples" / "cortex.toml")


# ── what check and serve say ─────────────────────────────────────────────


def test_the_server_lines_say_what_will_happen():
    lines = server_lines(ServerLimits(max_connections=256), 1.0)
    assert any("applied within 1 s" in line for line in lines)
    assert any("at most 256 open" in line for line in lines)
    assert any(line == "rate limit: none" for line in lines)
    limited = server_lines(ServerLimits(0, 2.0, None), None, tokens=False)
    assert not any("tokens" in line for line in limited)
    assert any("read once" in line for line in server_lines(ServerLimits(), None))
    assert any("no cap" in line for line in limited)
    assert any("2 recall(s) a second per caller, burst 5" in line for line in limited)


def test_a_cap_near_the_open_file_limit_is_a_warning(tmp_path, monkeypatch):
    import resource
    d = load(config(tmp_path))
    try:
        monkeypatch.setattr(resource, "getrlimit", lambda which: (300, 4096))
        d.limits = ServerLimits(max_connections=256)
        assert any("open files" in line for line in problems(d))
        monkeypatch.setattr(resource, "getrlimit", lambda which: (65536, 65536))
        assert not any("open files" in line for line in problems(d))
    finally:
        d.close()


def test_rate_limiting_without_tokens_warns_about_proxies(tmp_path):
    d = load(config(tmp_path, "[server]\nrate_limit_per_s = 5\n"))
    try:
        assert any("reverse proxy" in line for line in problems(d))
        d.auth = TokenAuth({"acme": new_token()})
        assert not any("reverse proxy" in line for line in problems(d))
    finally:
        d.close()


def test_summarize_includes_the_server_lines(tmp_path):
    d = load(config(tmp_path, "[server]\nrate_limit_per_s = 3\n"))
    try:
        text = "\n".join(summarize(d))
        assert "connections: at most 256" in text and "3 recall(s) a second" in text
    finally:
        d.close()


# ── the flags ────────────────────────────────────────────────────────────


def settings(args, plan=None):
    from cortex.__main__ import _server_settings
    ns = SimpleNamespace(tokens_reload_s=None, max_connections=None, rate_limit_per_s=None,
                         rate_limit_burst=None, max_inflight_per_caller=None)
    ns.__dict__.update(args)
    return _server_settings(ns, plan)


def test_without_a_config_the_defaults_apply():
    assert settings({}) == (ServerLimits(max_connections=256), 1.0, None)


def test_flags_override_the_config(tmp_path):
    plan = parse(config(tmp_path, "[server]\nmax_connections = 10\nrate_limit_per_s = 2\n"))
    limits, reload_s, error = settings({"max_connections": 99, "rate_limit_per_s": 7,
                                        "rate_limit_burst": 12, "tokens_reload_s": 5,
                                        "max_inflight_per_caller": 3}, plan)
    assert error is None and reload_s == 5.0
    assert limits == ServerLimits(99, 7.0, 12.0, 3)


def test_zero_on_a_flag_turns_a_configured_limit_off(tmp_path):
    plan = parse(config(tmp_path, "[server]\nrate_limit_per_s = 2\nrate_limit_burst = 9\n"))
    limits, reload_s, error = settings({"rate_limit_per_s": 0, "max_connections": 0,
                                        "tokens_reload_s": 0}, plan)
    assert error is None and reload_s is None
    assert limits == ServerLimits(0, None, None)


@pytest.mark.parametrize("args, flag", [
    ({"tokens_reload_s": -1}, "--tokens-reload-s"), ({"tokens_reload_s": 99999}, "--tokens-reload-s"),
    ({"tokens_reload_s": 0.001}, "--tokens-reload-s"),
    ({"max_connections": -5}, "--max-connections"),
    ({"max_inflight_per_caller": -1}, "--max-inflight-per-caller"), ({"rate_limit_burst": 5}, "--rate-limit-burst"),
    ({"rate_limit_per_s": -1}, "--rate-limit-per-s"),
    ({"rate_limit_per_s": 1e9}, "--rate-limit-per-s"),
    ({"rate_limit_per_s": 1, "rate_limit_burst": 0.1}, "--rate-limit-burst")])
def test_a_nonsense_flag_is_an_error_message_that_names_the_flag(args, flag):
    limits, reload_s, error = settings(args)
    assert limits is None and error.startswith(flag)


def test_a_reload_interval_of_a_millisecond_is_refused_in_the_config_and_on_the_command_line(
        tmp_path):
    assert "tokens_reload_s" in refused(tmp_path, "[server]\ntokens_reload_s = 0.001\n")
    parse(config(tmp_path, "[server]\ntokens_reload_s = 0.1\n"))


def test_a_burst_in_the_config_does_not_survive_turning_the_rate_off_on_the_command_line(tmp_path):
    plan = parse(config(tmp_path, "[server]\nrate_limit_per_s = 2\nrate_limit_burst = 9\n"))
    limits, _, error = settings({"rate_limit_per_s": 0}, plan)
    assert error is None and limits.rate_limit_per_s is None and limits.rate_limit_burst is None


def run_cli(*args):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"),
                                                        os.environ.get("PYTHONPATH", "")])}
    env.pop("CORTEX_CONFIG", None)
    env.pop("CORTEX_TOKENS_FILE", None)
    return subprocess.run([sys.executable, "-m", "cortex", *args], capture_output=True,
                          text=True, env=env, timeout=60)


def test_check_reports_the_limits_and_the_reload(tmp_path):
    tokens = tmp_path / "tokens.json"
    tokens.write_text(json.dumps({"acme": new_token()}))
    os.chmod(tokens, 0o600)
    out = run_cli("check", "--config", str(config(tmp_path)), "--tokens-file", str(tokens),
                  "--rate-limit-per-s", "4", "--max-connections", "50", "--tokens-reload-s", "2")
    assert out.returncode == 0, out.stderr
    assert "applied within 2 s" in out.stdout
    assert "at most 50 open" in out.stdout and "4 recall(s) a second" in out.stdout


def test_check_exits_2_for_a_flag_serve_would_refuse(tmp_path):
    out = run_cli("check", "--config", str(config(tmp_path)), "--rate-limit-burst", "5")
    assert out.returncode == 2 and "--rate-limit-burst needs a rate" in out.stdout


def test_serve_refuses_a_nonsense_flag_before_starting(tmp_path):
    out = run_cli("serve", "--config", str(config(tmp_path)), "--max-connections", "-3")
    assert out.returncode == 2 and "--max-connections must be" in out.stderr


# ── a followed tokens file over a real server ────────────────────────────


def call(port, token, path="/recall"):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("POST", path, body=json.dumps({"query": "Alice"}),
                     headers={"Authorization": f"Bearer {token}",
                              "Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        return resp.status
    finally:
        conn.close()


def metrics_text(port, token):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/metrics", headers={"Authorization": f"Bearer {token}"})
        return conn.getresponse().read().decode()
    finally:
        conn.close()


def poll(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


@pytest.fixture
def followed(tmp_path):
    tokens = {name: new_token() for name in ("acme", "globex", "ops")}
    path = tmp_path / "tokens.json"

    def write(mapping, admins=("ops",)):
        tmp = path.with_name("tokens.json.new")
        tmp.write_text(json.dumps({"tokens": mapping, "admins": list(admins)}))
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)

    write({"acme": tokens["acme"], "ops": tokens["ops"]})
    auth = TokenAuth.from_file(path)
    metrics = PrometheusTelemetry()
    router = Router({"locus": LocusBrain()}, telemetry=metrics,
                    tenants={"acme": TenantConfig()})
    follow_tokens(auth, 0.02, router=router, metrics=metrics)
    httpd, port = serve_background(router, auth=auth, metrics=metrics)
    yield SimpleNamespace(port=port, tokens=tokens, write=write, path=path, metrics=metrics,
                          auth=auth)
    httpd.shutdown()
    httpd.server_close()
    auth.close()
    router.close()


def test_a_revoked_token_stops_working_and_a_new_one_starts_without_a_restart(followed):
    f = followed
    assert call(f.port, f.tokens["acme"]) == 200
    assert call(f.port, f.tokens["globex"]) == 401
    f.write({"globex": f.tokens["globex"], "ops": f.tokens["ops"]})
    assert poll(lambda: call(f.port, f.tokens["globex"]) == 200)
    assert call(f.port, f.tokens["acme"]) == 401


def test_the_metrics_count_reloads_and_show_a_stale_file(followed):
    f = followed
    ops = f.tokens["ops"]
    assert "cortex_tokens_file_stale 0" in metrics_text(f.port, ops)
    f.path.write_text("{not json")
    assert poll(lambda: "cortex_tokens_file_stale 1" in metrics_text(f.port, ops))
    assert 'cortex_tokens_reload_total{result="error"} 1' in metrics_text(f.port, ops)
    assert call(f.port, f.tokens["acme"]) == 200                # the last good tokens stay
    f.write({"acme": f.tokens["acme"], "ops": ops, "globex": f.tokens["globex"]})
    assert poll(lambda: "cortex_tokens_file_stale 0" in metrics_text(f.port, ops))
    assert 'cortex_tokens_reload_total{result="ok"} 1' in metrics_text(f.port, ops)


def test_a_principal_with_no_tenant_entry_is_reported_after_a_reload(followed, caplog):
    f = followed
    with caplog.at_level(logging.WARNING, logger="cortex.server"):
        f.write({"acme": f.tokens["acme"], "ops": f.tokens["ops"], "newcomer": new_token()})
        assert poll(lambda: any("newcomer" in r.getMessage() for r in caplog.records))
    assert any("no tenant entry" in r.getMessage() for r in caplog.records)


def test_a_deployment_close_stops_the_watcher(tmp_path):
    tokens = tmp_path / "t.json"
    tokens.write_text(json.dumps({"acme": new_token()}))
    os.chmod(tokens, 0o600)
    d = load(config(tmp_path))
    d.auth = TokenAuth.from_file(tokens, reload_s=0.05)
    thread = d.auth._watcher
    d.close()
    assert not thread.is_alive()


def test_two_servers_do_not_share_followed_state(tmp_path):
    one = tmp_path / "one.json"
    one.write_text(json.dumps({"acme": new_token()}))
    os.chmod(one, 0o600)
    a, b = TokenAuth.from_file(one, reload_s=0.05), TokenAuth.from_file(one, reload_s=0.05)
    try:
        assert a._watcher is not b._watcher
    finally:
        a.close()
        b.close()


def test_a_socket_to_the_server_still_works_after_all_this(followed):
    with socket.create_connection(("127.0.0.1", followed.port), timeout=5) as s:
        s.sendall(b"GET /health HTTP/1.0\r\n\r\n")
        assert s.recv(100).startswith(b"HTTP/1.0 200")


def test_the_watcher_of_a_followed_file_is_running(followed):
    assert followed.auth._watcher.is_alive() and followed.auth._watcher.daemon
