"""`max_stale_s`: a tokens file that stays bad for too long refuses every
token (fail closed), and recovers when the file is fixed."""
import json
import os
import textwrap

import pytest

import cortex.auth as auth_module
from cortex import PrometheusTelemetry, TokenAuth
from cortex.auth import new_token
from cortex.config import ConfigError, load, parse, summarize
from cortex.server import follow_tokens

DEMO = '[brains.locus]\nkind = "demo-locus"\n'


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


def test_by_default_a_bad_file_never_closes(setup, clock):
    auth, path, header = setup
    path.write_text("{bad")
    auth.reload_now()
    clock[0] += 10 ** 6
    auth.reload_now()
    assert auth.stale and not auth.failed_closed and auth.authenticate(header) == "acme"


def test_after_the_limit_every_token_is_refused_until_the_file_is_fixed(setup, clock, caplog):
    auth, path, header = setup
    good = path.read_text()
    auth.max_stale_s = 60.0
    events = []
    auth.watch(3600, on_event=events.append)
    try:
        path.write_text("{bad")
        auth.reload_now()
        clock[0] += 59.9
        auth.reload_now()
        assert auth.authenticate(header) == "acme" and not auth.failed_closed
        clock[0] += 0.1                                  # exactly the limit
        assert auth.failed_closed and auth.authenticate(header) is None
        with caplog.at_level("ERROR", logger="cortex.auth"):
            auth.reload_now()
            auth.reload_now()
        closed = [r for r in caplog.records if "every token is refused" in r.getMessage()]
        assert len(closed) == 1 and [e["event"] for e in events].count("closed") == 1
        path.write_text(good)
        auth.reload_now()
        assert not auth.failed_closed and auth.authenticate(header) == "acme"
    finally:
        auth.close()


def test_the_clock_runs_from_the_first_bad_file_not_the_latest(setup, clock):
    auth, path, header = setup
    auth.max_stale_s = 60.0
    path.write_text("{one")
    auth.reload_now()
    clock[0] += 40
    path.write_text("{two")                              # another bad file: still bad since t0
    auth.reload_now()
    clock[0] += 25
    assert auth.failed_closed and auth.authenticate(header) is None


def test_a_deleted_file_closes_too(setup, clock):
    auth, path, header = setup
    auth.max_stale_s = 5.0
    path.unlink()
    auth.reload_now()
    clock[0] += 5
    assert auth.authenticate(header) is None


def test_follow_tokens_sets_it_checks_it_and_reports_it(setup):
    auth, path, _ = setup
    metrics = PrometheusTelemetry()
    for bad in (0.5, True, "60", -1):
        with pytest.raises(ValueError):
            follow_tokens(auth, 1.0, max_stale_s=bad)
    try:
        follow_tokens(auth, 1.0, metrics=metrics, max_stale_s=60)
        assert auth.max_stale_s == 60.0
        assert "cortex_tokens_fail_closed 0\n" in metrics.render()
    finally:
        auth.close()


def cfg(tmp_path, server):
    path = tmp_path / "c.toml"
    path.write_text(DEMO + "[server]\n" + textwrap.dedent(server))
    return path


def test_the_config_key(tmp_path):
    assert parse(cfg(tmp_path, "")).tokens_max_stale_s is None
    assert parse(cfg(tmp_path, "tokens_max_stale_s = 0\n")).tokens_max_stale_s is None
    assert parse(cfg(tmp_path, "tokens_max_stale_s = 300\n")).tokens_max_stale_s == 300.0
    for bad, needle in (("tokens_max_stale_s = -1\n", "tokens_max_stale_s"),
                        ("tokens_max_stale_s = 0.5\n", "at least tokens_reload_s"),
                        ("tokens_reload_s = 0\ntokens_max_stale_s = 60\n", "needs the tokens file"),
                        ('tokens_max_stale_s = "5m"\n', "tokens_max_stale_s")):
        with pytest.raises(ConfigError) as info:
            parse(cfg(tmp_path, bad))
        assert needle in str(info.value)


def test_check_says_it_fails_closed(tmp_path):
    d = load(cfg(tmp_path, "tokens_max_stale_s = 120\n"))
    try:
        d.auth = TokenAuth({"acme": new_token()})
        assert any("fail closed" in line and "120 s" in line for line in summarize(d))
    finally:
        d.close()


def test_the_example_documents_it():
    from pathlib import Path
    text = (Path(__file__).resolve().parent.parent / "examples" / "cortex.toml").read_text()
    assert "tokens_max_stale_s" in text


def test_a_file_that_never_reads_the_same_twice_cannot_keep_old_tokens_past_the_limit(
        setup, clock, monkeypatch):
    auth, path, header = setup
    auth.max_stale_s = 60.0
    auth.settle_s = 0.0001
    counter = [0]

    def always_different(p):
        counter[0] += 1
        return b'{"tokens": {"other": "token-%d-0123456789abcdef"}}' % counter[0]

    monkeypatch.setattr(auth_module, "_read_regular", always_different)
    assert auth.reload_now() is False                    # changed while settling: not applied
    assert not auth.stale and auth.authenticate(header) == "acme"
    clock[0] += 59
    auth.reload_now()
    assert auth.authenticate(header) == "acme"
    clock[0] += 1
    assert auth.failed_closed and auth.authenticate(header) is None


def test_a_write_caught_half_way_does_not_start_a_clock_that_outlives_it(setup, clock, monkeypatch):
    auth, path, header = setup
    auth.max_stale_s = 60.0
    auth.settle_s = 0.0001
    real = auth_module._read_regular
    reads = iter([b"{half", b"{half written"])
    monkeypatch.setattr(auth_module, "_read_regular", lambda p: next(reads))
    assert auth.reload_now() is False
    monkeypatch.setattr(auth_module, "_read_regular", real)
    auth.reload_now()                                     # the file on disk is the good one
    clock[0] += 10 ** 6
    assert not auth.failed_closed and auth.authenticate(header) == "acme"


def test_the_first_error_line_says_the_limit_applies(setup, clock, caplog):
    auth, path, _ = setup
    auth.max_stale_s = 90.0
    path.write_text("{bad")
    with caplog.at_level("ERROR", logger="cortex.auth"):
        auth.reload_now()
    assert "after 90 s of this, no token is accepted" in caplog.records[0].getMessage()
