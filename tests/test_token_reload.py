"""A tokens file that is followed (`TokenAuth.from_file(path, reload_s=...)`,
`watch()`): rotation and revocation without a restart, and what happens when
the file is wrong. Most tests drive `reload_now()` directly so nothing waits;
a few use the real watcher thread with a bounded poll."""
import hashlib
import json
import logging
import os
import threading
import time

import pytest

from cortex.auth import BAD_FILE_RELOG_S, TokenAuth, new_token, token_digest


def write(path, tokens, admins=None, *, atomic=True):
    body = {"tokens": tokens}
    if admins is not None:
        body["admins"] = admins
    raw = json.dumps(body)
    if atomic:
        tmp = path.with_name(path.name + ".new")
        tmp.write_text(raw)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    else:
        path.write_text(raw)
        os.chmod(path, 0o600)


def bearer(token):
    return f"Bearer {token}"


@pytest.fixture
def tokens():
    return {name: new_token() for name in ("acme", "globex", "ops", "initech")}


@pytest.fixture
def file(tmp_path, tokens):
    path = tmp_path / "tokens.json"
    write(path, {"acme": tokens["acme"], "ops": tokens["ops"]}, ["ops"])
    return path


def poll(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


# ── what a reload does ───────────────────────────────────────────────────


def test_a_new_token_works_and_a_removed_one_stops_working(file, tokens):
    auth = TokenAuth.from_file(file)
    assert auth.authenticate(bearer(tokens["acme"])) == "acme"
    assert auth.authenticate(bearer(tokens["globex"])) is None
    write(file, {"globex": tokens["globex"], "ops": tokens["ops"]}, ["ops"])
    assert auth.reload_now() is True
    assert auth.authenticate(bearer(tokens["globex"])) == "globex"
    assert auth.authenticate(bearer(tokens["acme"])) is None
    assert auth.principals() == ["globex", "ops"] and auth.reloads == 1


def test_rotation_gives_a_principal_both_tokens_then_drops_the_old_one(file, tokens):
    auth = TokenAuth.from_file(file)
    new = new_token()
    write(file, {"acme": [tokens["acme"], new], "ops": tokens["ops"]}, ["ops"])
    auth.reload_now()
    assert auth.authenticate(bearer(new)) == auth.authenticate(bearer(tokens["acme"])) == "acme"
    write(file, {"acme": new, "ops": tokens["ops"]}, ["ops"])
    auth.reload_now()
    assert auth.authenticate(bearer(tokens["acme"])) is None
    assert auth.authenticate(bearer(new)) == "acme"


def test_an_unchanged_file_is_not_a_reload(file):
    auth = TokenAuth.from_file(file)
    assert auth.reload_now() is False and auth.reloads == 0


def test_a_changed_file_is_applied_once_not_at_every_check(file, tokens):
    auth = TokenAuth.from_file(file)
    write(file, {"globex": tokens["globex"]})
    assert auth.reload_now() is True
    assert [auth.reload_now() for _ in range(3)] == [False] * 3 and auth.reloads == 1


def test_an_edit_that_keeps_the_size_and_the_modification_time_is_still_seen(file, tokens):
    auth = TokenAuth.from_file(file)
    before = file.stat()
    # Same length of token, so the same size; the times are put back.
    swapped = new_token()
    assert len(swapped) == len(tokens["acme"])
    write(file, {"acme": swapped, "ops": tokens["ops"]}, ["ops"], atomic=False)
    os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert file.stat().st_size == before.st_size
    assert auth.reload_now() is True
    assert auth.authenticate(bearer(swapped)) == "acme"
    assert auth.authenticate(bearer(tokens["acme"])) is None


def test_a_symlink_that_is_repointed_is_followed(tmp_path, tokens):
    # How Kubernetes updates a mounted secret.
    one, two = tmp_path / "one.json", tmp_path / "two.json"
    write(one, {"acme": tokens["acme"]})
    write(two, {"globex": tokens["globex"]})
    link = tmp_path / "tokens.json"
    link.symlink_to(one)
    auth = TokenAuth.from_file(link)
    link.unlink()
    link.symlink_to(two)
    assert auth.reload_now() is True
    assert auth.principals() == ["globex"]


def test_the_admins_follow_the_file(file, tokens):
    auth = TokenAuth.from_file(file)
    assert auth.admins == {"ops"} and auth.is_admin("ops")
    write(file, {"acme": tokens["acme"], "ops": tokens["ops"]}, ["acme"])
    auth.reload_now()
    assert auth.admins == {"acme"} and not auth.is_admin("ops")


def test_an_admin_that_lost_its_token_is_dropped_and_the_rest_of_the_edit_applies(
        file, tokens, caplog):
    auth = TokenAuth.from_file(file)
    # ops is removed but still listed as an admin; globex is added.
    write(file, {"acme": tokens["acme"], "globex": tokens["globex"]}, ["ops", "acme"])
    with caplog.at_level(logging.INFO, logger="cortex.auth"):
        assert auth.reload_now() is True
    assert auth.principals() == ["acme", "globex"] and auth.admins == {"acme"}
    assert any("ops is listed as an admin" in r.message for r in caplog.records)
    assert auth.authenticate(bearer(tokens["ops"])) is None


def test_the_first_read_still_refuses_an_admin_with_no_token(tmp_path, tokens):
    path = tmp_path / "t.json"
    write(path, {"acme": tokens["acme"]}, ["ops"])
    with pytest.raises(ValueError, match="every admin"):
        TokenAuth.from_file(path)


def test_the_callers_own_options_apply_to_every_reload(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"acme": "short-but-ok"}))
    os.chmod(path, 0o600)
    auth = TokenAuth.from_file(path, min_length=5)
    path.write_text(json.dumps({"acme": "abcdefgh"}))
    assert auth.reload_now() is True
    path.write_text(json.dumps({"acme": "abc"}))               # under the caller's minimum
    assert auth.reload_now() is False and auth.stale


# ── a file that is wrong ─────────────────────────────────────────────────


@pytest.mark.parametrize("content", ["{not json", "[]", '{"tokens": {}}', '{"tokens": {"a": 5}}',
                                     '{"tokens": {"acme": "too-short"}}', "", "\xff\xfe"])
def test_a_file_that_does_not_parse_leaves_the_old_tokens_in_force(file, tokens, content, caplog):
    auth = TokenAuth.from_file(file)
    file.write_bytes(content.encode("latin-1") if content == "\xff\xfe" else content.encode())
    with caplog.at_level(logging.ERROR, logger="cortex.auth"):
        assert auth.reload_now() is False
    assert auth.stale and auth.reload_failures == 1
    assert auth.authenticate(bearer(tokens["acme"])) == "acme"
    assert any("was not applied" in r.message and "still valid" in r.message
               for r in caplog.records)


def test_a_bad_file_is_logged_once_then_again_each_minute_and_never_leaks_a_token(
        file, tokens, caplog, monkeypatch):
    auth = TokenAuth.from_file(file)
    secret = "super-secret-token-value-123"
    file.write_text('{"tokens": {"acme": "' + secret + '"')       # truncated JSON
    now = [1000.0]
    monkeypatch.setattr("cortex.auth.time.monotonic", lambda: now[0])
    with caplog.at_level(logging.ERROR, logger="cortex.auth"):
        for _ in range(5):
            auth.reload_now()
        assert len(caplog.records) == 1 and auth.reload_failures == 1
        now[0] += BAD_FILE_RELOG_S + 1
        auth.reload_now()
        assert len(caplog.records) == 2 and auth.reload_failures == 1
    assert all(secret not in r.getMessage() for r in caplog.records)


def test_a_new_bad_file_after_another_bad_file_is_a_new_failure(file):
    auth = TokenAuth.from_file(file)
    file.write_text("{one")
    auth.reload_now()
    file.write_text("{two")
    auth.reload_now()
    assert auth.reload_failures == 2


def test_fixing_the_file_clears_the_stale_flag_and_applies_it(file, tokens):
    auth = TokenAuth.from_file(file)
    file.write_text("{bad")
    auth.reload_now()
    assert auth.stale
    write(file, {"globex": tokens["globex"]})
    assert auth.reload_now() is True and not auth.stale
    assert auth.principals() == ["globex"]


def test_putting_the_old_file_back_clears_the_stale_flag(file, tokens):
    auth = TokenAuth.from_file(file)
    original = file.read_text()
    file.write_text("{bad")
    auth.reload_now()
    file.write_text(original)
    assert auth.reload_now() is False and not auth.stale


def test_a_deleted_file_keeps_the_old_tokens_and_is_stale_until_it_is_back(file, tokens):
    auth = TokenAuth.from_file(file)
    saved = file.read_text()
    file.unlink()
    assert auth.reload_now() is False and auth.stale
    assert auth.authenticate(bearer(tokens["acme"])) == "acme"
    file.write_text(saved)
    auth.reload_now()
    assert not auth.stale


def test_a_fifo_in_place_of_the_file_cannot_hang_the_reload(file, tokens):
    auth = TokenAuth.from_file(file)
    file.unlink()
    os.mkfifo(file)
    done = threading.Event()
    result = []

    def attempt():
        result.append(auth.reload_now())
        done.set()

    threading.Thread(target=attempt, daemon=True).start()
    assert done.wait(5.0), "reloading a FIFO blocked"
    assert result == [False] and auth.stale
    assert auth.authenticate(bearer(tokens["acme"])) == "acme"


def test_a_directory_or_an_oversized_file_is_refused(file, tokens, tmp_path):
    auth = TokenAuth.from_file(file)
    file.unlink()
    file.mkdir()
    assert auth.reload_now() is False and auth.stale
    file.rmdir()
    file.write_bytes(b" " * ((1 << 20) + 5))
    assert auth.reload_now() is False
    assert auth.authenticate(bearer(tokens["acme"])) == "acme"


def test_reading_the_file_the_first_time_refuses_a_fifo_too(tmp_path):
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="not a regular file"):
        TokenAuth.from_file(fifo)


def test_a_reload_never_raises_even_with_warnings_as_errors(file, tokens, recwarn):
    # A file readable by everyone holding tokens in clear is reported by the
    # first read (a warning) and, on a reload, logged: a warning raised inside
    # the watcher would end it.
    import warnings
    auth = TokenAuth.from_file(file)
    write(file, {"globex": tokens["globex"]})
    os.chmod(file, 0o666)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert auth.reload_now() is True
    assert auth.principals() == ["globex"]


# ── events ───────────────────────────────────────────────────────────────


def test_listeners_hear_what_changed_and_what_failed(file, tokens):
    auth = TokenAuth.from_file(file)
    events = []
    auth.watch(3600, on_event=events.append)
    try:
        write(file, {"acme": tokens["acme"], "globex": tokens["globex"]})
        auth.reload_now()
        file.write_text("{bad")
        auth.reload_now()
        write(file, {"acme": tokens["acme"]})
        auth.reload_now()
    finally:
        auth.close()
    kinds = [e["event"] for e in events]
    assert kinds == ["reloaded", "failed", "reloaded", "recovered"] or \
        kinds == ["reloaded", "failed", "recovered", "reloaded"]
    first = events[0]
    assert first["added"] == ["globex"] and first["removed"] == ["ops"]
    assert "ValueError" in events[1]["error"] or "JSON" in events[1]["error"]


def test_a_listener_that_raises_does_not_end_the_reload(file, tokens):
    auth = TokenAuth.from_file(file)

    def boom(event):
        raise RuntimeError("listener broke")

    auth.watch(3600, on_event=boom)
    try:
        write(file, {"globex": tokens["globex"]})
        assert auth.reload_now() is True
    finally:
        auth.close()
    assert auth.principals() == ["globex"]


# ── the watcher thread ───────────────────────────────────────────────────


def test_a_watched_file_is_followed_without_anyone_calling_anything(file, tokens):
    auth = TokenAuth.from_file(file, reload_s=0.02)
    try:
        write(file, {"globex": tokens["globex"]})
        assert poll(lambda: auth.authenticate(bearer(tokens["globex"])) == "globex")
        assert auth.authenticate(bearer(tokens["acme"])) is None
    finally:
        auth.close()


def test_close_stops_the_watcher_and_keeps_the_tokens(file, tokens):
    auth = TokenAuth.from_file(file, reload_s=0.02)
    thread = auth._watcher
    auth.close()
    assert not thread.is_alive()
    write(file, {"globex": tokens["globex"]})
    time.sleep(0.1)
    assert auth.authenticate(bearer(tokens["acme"])) == "acme"


def test_watching_twice_starts_one_thread(file):
    def watchers():
        return sum(t.name == "cortex-tokens-reload" and t.is_alive() for t in threading.enumerate())

    before = watchers()
    auth = TokenAuth.from_file(file, reload_s=0.05)
    try:
        first = auth._watcher
        auth.watch(0.05)
        assert auth._watcher is first and watchers() == before + 1
    finally:
        auth.close()


@pytest.mark.parametrize("bad", [0, -1, True, float("nan"), float("inf"), 3601, "1", 1e-6,
                                 0.0005])
def test_nonsense_intervals_are_refused(file, bad):
    with pytest.raises(ValueError):
        TokenAuth.from_file(file, reload_s=bad)
    auth = TokenAuth.from_file(file)
    with pytest.raises(ValueError):
        auth.watch(bad)


def test_the_interval_is_a_keyword_so_a_positional_second_argument_is_still_an_error(file):
    with pytest.raises(TypeError):
        TokenAuth.from_file(file, 5)


def test_admins_can_still_be_assigned(file, tokens):
    auth = TokenAuth.from_file(file)
    auth.admins = ["acme"]
    assert auth.admins == {"acme"} and auth.is_admin("acme") and not auth.is_admin("ops")


def test_an_applied_reload_is_a_warning_so_it_shows_without_logging_configured(file, tokens,
                                                                              caplog):
    auth = TokenAuth.from_file(file)
    write(file, {"globex": tokens["globex"]})
    with caplog.at_level(logging.WARNING, logger="cortex.auth"):
        auth.reload_now()
    assert any("tokens reloaded" in r.getMessage() and r.levelno == logging.WARNING
               for r in caplog.records)


def test_only_a_token_auth_made_from_a_file_can_be_watched(tokens):
    with pytest.raises(ValueError, match="from_file"):
        TokenAuth({"acme": tokens["acme"]}).watch(1.0)


def test_a_token_in_both_versions_is_never_refused_while_the_file_flips(file, tokens):
    # Readers authenticating a token that is in every version of the file must
    # always be served, however the writer replaces the file.
    auth = TokenAuth.from_file(file, reload_s=0.005)
    stop = threading.Event()
    refused = []

    def reader():
        while not stop.is_set():
            if auth.authenticate(bearer(tokens["acme"])) != "acme":
                refused.append(1)
            time.sleep(0.0002)                    # let the writer have the interpreter

    readers = [threading.Thread(target=reader) for _ in range(3)]
    for t in readers:
        t.start()
    try:
        for i in range(100):
            extra = {"globex": tokens["globex"]} if i % 2 else {"initech": tokens["initech"]}
            write(file, {"acme": tokens["acme"], **extra}, atomic=(i % 3 != 0))
            time.sleep(0.002)
        # A file that keeps changing is not applied (it must read the same twice); once the
        # writer stops, the last version is.
        write(file, {"acme": tokens["acme"], "ops": tokens["ops"]})
        assert poll(lambda: auth.authenticate(bearer(tokens["ops"])) == "ops")
    finally:
        stop.set()
        for t in readers:
            t.join()
        auth.close()
    assert refused == []


def test_a_file_that_reads_differently_twice_is_a_write_in_progress_and_waits(file, tokens,
                                                                               monkeypatch):
    import cortex.auth as auth_module
    auth = TokenAuth.from_file(file)
    auth.settle_s = 0.001
    reads = [b'{"tokens": {"globex": "' + tokens["globex"].encode() + b'"}}',
             b'{"tokens": {"globex": "' + tokens["globex"].encode() + b'", "half',
             ]
    real = auth_module._read_regular
    calls = iter(reads)
    monkeypatch.setattr(auth_module, "_read_regular", lambda path: next(calls))
    assert auth.reload_now() is False                      # the two reads differ: not applied
    assert auth.reloads == 0 and not auth.stale and auth.reload_failures == 0
    assert auth.authenticate(bearer(tokens["acme"])) == "acme"
    monkeypatch.setattr(auth_module, "_read_regular", real)
    write(file, {"globex": tokens["globex"]})
    assert auth.reload_now() is True                       # a stable file is applied
    assert auth.principals() == ["globex"]


def test_the_log_of_a_reload_names_a_few_principals_each_cut_short(tmp_path, caplog):
    path = tmp_path / "t.json"
    write(path, {"p": new_token()})
    auth = TokenAuth.from_file(path)
    write(path, {("n" * 100) + str(i): new_token() for i in range(30)})
    with caplog.at_level(logging.WARNING, logger="cortex.auth"):
        auth.reload_now()
    text = next(r.getMessage() for r in caplog.records if "tokens reloaded" in r.getMessage())
    assert "and 20 more" in text and ("n" * 41) not in text and len(text) < 800


def test_an_unreadable_file_is_logged_again_when_the_reason_changes(file, caplog):
    auth = TokenAuth.from_file(file)
    file.unlink()
    file.mkdir()
    with caplog.at_level(logging.ERROR, logger="cortex.auth"):
        auth.reload_now()
        auth.reload_now()
        assert len(caplog.records) == 1
        file.rmdir()                                      # now it is missing: another reason
        auth.reload_now()
    assert len(caplog.records) == 2 and auth.reload_failures == 2


def test_a_token_auth_that_is_dropped_without_close_is_collected_and_its_thread_ends(file):
    import gc
    for _ in range(20):
        TokenAuth.from_file(file, reload_s=0.01)               # nobody keeps it, nobody closes it
    gc.collect()
    assert poll(lambda: not any(t.name == "cortex-tokens-reload" and t.is_alive()
                                for t in threading.enumerate()), timeout=5.0)


def test_a_listener_may_call_back_into_the_object_without_deadlocking(file, tokens):
    auth = TokenAuth.from_file(file)
    done = threading.Event()
    seen = []

    def listener(event):
        seen.append(event["event"])
        auth.reload_now()                 # the lock is already held by this thread
        auth.close()                      # and so is a stop from inside the thread
        done.set()

    auth.watch(3600, on_event=listener)
    write(file, {"globex": tokens["globex"]})
    t = threading.Thread(target=auth.reload_now, daemon=True)
    t.start()
    assert done.wait(5.0), "a listener that calls back deadlocked the reload"
    t.join(5.0)
    assert seen == ["reloaded"] and auth.principals() == ["globex"]


def test_a_reload_that_finishes_after_close_applies_nothing(file, tokens):
    auth = TokenAuth.from_file(file)
    write(file, {"globex": tokens["globex"]})
    stopped = threading.Event()
    stopped.set()
    assert auth.reload_now(stopped) is False
    assert auth.principals() == ["acme", "ops"]
    assert auth.reload_now() is True                      # a manual reload is not affected


def test_a_failure_in_reporting_a_reload_does_not_make_it_a_refused_file(file, tokens, monkeypatch,
                                                                        caplog):
    import cortex.auth as auth_module
    auth = TokenAuth.from_file(file)

    def explode(path, tokens):
        raise RuntimeError("the report broke")

    monkeypatch.setattr(auth_module, "_exposure_problems", explode)
    write(file, {"globex": tokens["globex"]})
    assert auth.reload_now() is True and not auth.stale and auth.reload_failures == 0
    assert auth.authenticate(bearer(tokens["globex"])) == "globex"
    assert auth.authenticate(bearer(tokens["acme"])) is None


def test_the_digest_is_of_the_bytes_read(file):
    auth = TokenAuth.from_file(file)
    assert auth._source.digest == hashlib.sha256(file.read_bytes()).digest()


def test_a_digest_in_the_file_works_like_a_token(tmp_path, tokens):
    path = tmp_path / "t.json"
    write(path, {"acme": token_digest(tokens["acme"])})
    auth = TokenAuth.from_file(path)
    write(path, {"acme": token_digest(tokens["acme"]), "globex": token_digest(tokens["globex"])})
    auth.reload_now()
    assert auth.authenticate(bearer(tokens["globex"])) == "globex"
