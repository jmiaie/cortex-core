"""Gaps in `tokens_max_stale_s` found by mutation: the CLI path end to end (a
real watcher, `cortex serve --config`), the second closure after a recovery,
the gauge's value, the boundaries, and what `cortex check` prints."""
import json
import os
import textwrap
import time

import pytest

import cortex.auth as auth_module
from cortex import PrometheusTelemetry, TokenAuth
from cortex.__main__ import main
from cortex.auth import new_token
from cortex.config import ConfigError, load, parse, summarize
from cortex.server import follow_tokens

DEMO = '[brains.locus]\nkind = "demo-locus"\n'


def poll(condition, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


@pytest.fixture
def clock(monkeypatch):
    now = [5000.0]
    monkeypatch.setattr(auth_module.time, "monotonic", lambda: now[0])
    return now


@pytest.fixture
def setup(tmp_path):
    token = new_token()
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"tokens": {"acme": token}, "admins": ["acme"]}))
    os.chmod(path, 0o600)
    auth = TokenAuth.from_file(path)
    auth.settle_s = 0
    return auth, path, f"Bearer {token}"


def write_config(tmp_path, tokens_path, server):
    cfg = tmp_path / "c.toml"
    cfg.write_text(DEMO + f'[server]\ntokens_file = "{tokens_path}"\n' + textwrap.dedent(server))
    return cfg


def serve_and_watch(monkeypatch, argv, act):
    """Run `cortex serve` with the HTTP loop replaced by `act(auth)`."""
    seen = {}

    def fake_serve(router, host, port, auth=None, **kw):
        seen["auth"] = auth
        act(auth)

    monkeypatch.setattr("cortex.server.serve", fake_serve)
    assert main(["serve", "--port", "0"] + argv) == 0
    return seen["auth"]


# ── the CLI path, with the real watcher ──────────────────────────────────


def test_cortex_serve_with_the_config_key_closes_and_recovers(tmp_path, monkeypatch):
    token = new_token()
    path = tmp_path / "t.json"
    good = json.dumps({"tokens": {"acme": token}})
    path.write_text(good)
    os.chmod(path, 0o600)
    cfg = write_config(tmp_path, path, "tokens_reload_s = 0.1\ntokens_max_stale_s = 0.3\n")
    header, outcome = f"Bearer {token}", {}

    def act(auth):
        outcome["limit"] = auth.max_stale_s
        outcome["before"] = auth.authenticate(header)
        path.write_text("{bad")
        outcome["closed"] = poll(lambda: auth.authenticate(header) is None)
        path.write_text(good)
        outcome["reopened"] = poll(lambda: auth.authenticate(header) == "acme")

    serve_and_watch(monkeypatch, ["--config", str(cfg)], act)
    assert outcome == {"limit": 0.3, "before": "acme", "closed": True, "reopened": True}


def test_the_command_line_interval_raises_the_limit_to_itself(tmp_path, monkeypatch):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"tokens": {"acme": new_token()}}))
    os.chmod(path, 0o600)
    cfg = write_config(tmp_path, path, "tokens_reload_s = 0.1\ntokens_max_stale_s = 0.3\n")
    got = {}
    serve_and_watch(monkeypatch, ["--config", str(cfg), "--tokens-reload-s", "2"],
                    lambda auth: got.update(limit=auth.max_stale_s))
    assert got["limit"] == 2.0


def test_a_tokens_file_on_the_command_line_gets_the_configured_limit(tmp_path, monkeypatch):
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"tokens": {"acme": new_token()}}))
    os.chmod(other, 0o600)
    cfg = write_config(tmp_path, tmp_path / "unused.json",
                       "tokens_reload_s = 0.1\ntokens_max_stale_s = 7\n")
    got = {}
    serve_and_watch(monkeypatch, ["--config", str(cfg), "--tokens-file", str(other)],
                    lambda auth: got.update(limit=auth.max_stale_s))
    assert got["limit"] == 7.0


def test_without_the_key_or_without_following_the_limit_is_off(tmp_path, monkeypatch):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"tokens": {"acme": new_token()}}))
    os.chmod(path, 0o600)
    off = write_config(tmp_path, path, "tokens_reload_s = 0.1\n")
    got = {}
    serve_and_watch(monkeypatch, ["--config", str(off)],
                    lambda auth: got.update(plain=auth.max_stale_s))
    on = write_config(tmp_path, path, "tokens_reload_s = 0.1\ntokens_max_stale_s = 5\n")
    serve_and_watch(monkeypatch, ["--config", str(on), "--tokens-reload-s", "0"],
                    lambda auth: got.update(once=auth.max_stale_s))
    assert got == {"plain": None, "once": None}


def test_the_banner_names_the_limit(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"tokens": {"acme": new_token()}}))
    os.chmod(path, 0o600)
    cfg = write_config(tmp_path, path, "tokens_reload_s = 0.1\ntokens_max_stale_s = 45\n")
    serve_and_watch(monkeypatch, ["--config", str(cfg)], lambda auth: None)
    assert "fail closed after 45 s unusable" in capsys.readouterr().err


# ── the auth object ──────────────────────────────────────────────────────


def test_a_second_closure_after_a_recovery_is_logged_again(setup, clock, caplog):
    auth, path, header = setup
    good = path.read_text()
    auth.max_stale_s = 10.0
    events = []
    auth.watch(3600, on_event=events.append)
    try:
        with caplog.at_level("ERROR", logger="cortex.auth"):
            for _ in range(2):
                path.write_text("{bad")
                auth.reload_now()
                clock[0] += 10
                auth.reload_now()
                assert auth.authenticate(header) is None
                path.write_text(good)
                auth.reload_now()
                assert auth.authenticate(header) == "acme"
        closed = [r for r in caplog.records if "every token is refused" in r.getMessage()]
        assert len(closed) == 2
        assert [e["event"] for e in events].count("closed") == 2
        assert [e["event"] for e in events].count("recovered") == 2
    finally:
        auth.close()


def test_a_recovery_restarts_the_clock(setup, clock):
    auth, path, header = setup
    good = path.read_text()
    auth.max_stale_s = 10.0
    path.write_text("{bad")
    auth.reload_now()
    clock[0] += 9
    path.write_text(good)
    auth.reload_now()                                    # fixed just in time
    clock[0] += 5
    path.write_text("{bad again")
    auth.reload_now()
    clock[0] += 9                                        # 14 s since the first, 9 since this one
    assert not auth.failed_closed and auth.authenticate(header) == "acme"


@pytest.mark.parametrize("header", [None, 7, b"Bearer x", ["Bearer x"]])
def test_a_header_that_is_not_text_is_none_open_or_closed(setup, clock, header):
    auth, path, _ = setup
    assert auth.authenticate(header) is None
    auth.max_stale_s = 1.0
    path.write_text("{bad")
    auth.reload_now()
    clock[0] += 5
    assert auth.failed_closed and auth.authenticate(header) is None


def test_a_header_that_is_text_is_refused_while_closed_even_if_the_token_is_unknown(setup, clock):
    auth, path, header = setup
    auth.max_stale_s = 1.0
    path.write_text("{bad")
    auth.reload_now()
    clock[0] += 5
    assert auth.authenticate(header) is None and auth.authenticate("Bearer " + new_token()) is None
    assert auth.principals() == ["acme"]                 # the tokens are kept, only refused


# ── the gauge and the follower ───────────────────────────────────────────


def test_the_gauge_is_one_only_once_closed(setup, clock):
    auth, path, _ = setup
    metrics = PrometheusTelemetry()
    try:
        follow_tokens(auth, 3600.0, metrics=metrics, max_stale_s=3600.0)
        auth.max_stale_s = 60.0
        assert "cortex_tokens_fail_closed 0\n" in metrics.render()
        path.write_text("{bad")
        auth.reload_now()
        text = metrics.render()
        assert "cortex_tokens_file_stale 1\n" in text and "cortex_tokens_fail_closed 0\n" in text
        clock[0] += 60
        assert "cortex_tokens_fail_closed 1\n" in metrics.render()
        path.write_text(json.dumps({"tokens": {"acme": new_token()}}))
        auth.reload_now()
        assert "cortex_tokens_fail_closed 0\n" in metrics.render()
    finally:
        auth.close()


def test_follow_tokens_accepts_a_limit_equal_to_the_interval(setup):
    auth, _, _ = setup
    try:
        follow_tokens(auth, 1.0, max_stale_s=1.0)
        assert auth.max_stale_s == 1.0
    finally:
        auth.close()


def test_follow_tokens_without_a_limit_leaves_it_off(setup):
    auth, _, _ = setup
    try:
        follow_tokens(auth, 1.0)
        assert auth.max_stale_s is None
    finally:
        auth.close()


# ── the config ───────────────────────────────────────────────────────────


def cfg(tmp_path, server):
    path = tmp_path / "c2.toml"
    path.write_text(DEMO + "[server]\n" + textwrap.dedent(server))
    return path


def test_the_config_boundaries(tmp_path):
    week = 7 * 86400
    assert parse(cfg(tmp_path, f"tokens_max_stale_s = {week}\n")).tokens_max_stale_s == week
    with pytest.raises(ConfigError):
        parse(cfg(tmp_path, f"tokens_max_stale_s = {week + 1}\n"))
    # equal to the interval is allowed
    plan = parse(cfg(tmp_path, "tokens_reload_s = 5\ntokens_max_stale_s = 5\n"))
    assert plan.tokens_max_stale_s == 5.0


def test_the_key_reaches_the_deployment(tmp_path):
    d = load(cfg(tmp_path, "tokens_max_stale_s = 90\n"))
    try:
        assert d.tokens_max_stale_s == 90.0
    finally:
        d.close()


def test_check_prints_the_line_only_with_auth_and_a_followed_file(tmp_path):
    d = load(cfg(tmp_path, "tokens_max_stale_s = 120\n"))
    try:
        said = lambda: [x for x in summarize(d) if "fail closed" in x]   # noqa: E731
        assert said() == []                              # no auth
        d.auth = TokenAuth({"acme": new_token()})
        assert len(said()) == 1
        d.tokens_reload_s = None                         # `--tokens-reload-s 0`
        assert said() == []
    finally:
        d.close()


def test_cortex_check_prints_it_for_a_config_with_a_tokens_file(tmp_path, capsys):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"tokens": {"acme": new_token()}}))
    os.chmod(path, 0o600)
    c = write_config(tmp_path, path, "tokens_reload_s = 1\ntokens_max_stale_s = 30\n")
    assert main(["check", "--config", str(c)]) == 0
    out = capsys.readouterr().out
    assert "fail closed: if it stays unusable for 30 s" in out
