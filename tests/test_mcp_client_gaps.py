"""Behaviour of the MCP client and McpBrain that the first set of tests
(test_mcp_client.py and friends) leaves unpinned. Found by mutation testing:
each test here fails against at least one realistic change to the code that
the older tests let through. Pinned numbers are written as literals on purpose:
a test that imports the constant it checks cannot notice the constant changing.

Nothing here sleeps for more than a moment, and nothing relies on a race: the
circuit breaker is driven with a fake clock, the lifecycle tests use marker
files the scripted server (tests/gap_mcp_server.py) writes, and waits are
`wait_for` polls with a generous ceiling, never a fixed sleep.
"""
import base64
import json
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from cortex.adapters import McpBrain
from cortex.adapters import mcp_brain as mcp_brain_module
from cortex.adapters.mcp_brain import McpMappingError
from cortex.adapters.mcp_client import (DEFAULT_MAX_MESSAGE_BYTES, McpBusyError, McpClientError,
                                        McpConnectionError, McpProtocolError, McpStarting,
                                        McpTimeout, child_environment, clean)
from cortex.trust import Trust

GAP = Path(__file__).with_name("gap_mcp_server.py")


def wait_for(predicate, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


@pytest.fixture
def make(tmp_path):
    made = []

    def factory(flags="", env=None, **kw):
        log = tmp_path / f"gap{len(made)}.jsonl"
        kw.setdefault("timeout_s", 15.0)
        brain = McpBrain(command=[sys.executable, str(GAP)], tool=kw.pop("tool", "search"),
                         env={"GAP": flags, "GAP_LOG": str(log), "GAP_MARK_DIR": str(tmp_path),
                              **(env or {})}, name="remote", **kw)
        brain.log = log
        made.append(brain)
        return brain
    yield factory
    for b in made:
        b.close()


def received(brain):
    if not brain.log.exists():
        return []
    return [json.loads(line)["in"] for line in brain.log.read_text().splitlines()
            if line and '"in"' in line]


def methods(brain):
    return [m.get("method") for m in received(brain)]


def barrier(brain):
    """Returns once the server has read everything this client wrote so far: the server
    handles its input in order, so its answer to a later request means it logged the
    earlier messages."""
    assert brain._client._conn.request("ping", {}, 10.0)["error"]["code"] == -32601


# ── a client that answers with canned data (no process, no clock) ────────


class Stub:
    _conn = object()

    def __init__(self, result=None, tools=None):
        self.result = result if result is not None else {"content": [
            {"type": "text", "text": json.dumps({"results": [{"slug": "a", "text": "hello"}]})}]}
        self.tool_list = tools if tools is not None else [
            {"name": "search", "inputSchema": {"type": "object", "properties": {"query": {}}}}]
        self.calls = []

    def tools(self, timeout_s=1.0):
        return self.tool_list

    def find_tool(self, name, timeout_s=1.0):
        tool = next((t for t in self.tool_list if t.get("name") == name), None)
        return tool, [t["name"] for t in self.tool_list if t is not tool][:12], False

    def call_tool(self, name, arguments, timeout_s):
        self.calls.append((name, arguments))
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result

    def describe(self):
        return {}

    def close(self):
        pass


def rows_result(rows):
    return {"content": [{"type": "text", "text": json.dumps({"results": rows})}]}


def stubbed(rows=None, **kw):
    tools = kw.pop("tools", None)
    result = rows_result(rows) if rows is not None else None
    return McpBrain(command=["x"], tool="search", client=Stub(result, tools), name="remote", **kw)


# ── the environment a started server gets ────────────────────────────────

ALLOWED = {"PATH", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TEMP", "TMP", "SYSTEMROOT", "COMSPEC",
           "PATHEXT"}


def test_the_inherited_environment_is_exactly_the_documented_list():
    source = {name: "v" for name in ALLOWED}
    source.update({"HOME": "/h", "USER": "u", "SHELL": "/bin/sh", "PYTHONPATH": "/p",
                   "LC_MESSAGES": "C", "LC_TIME": "C", "SSH_AUTH_SOCK": "/s",
                   "ANTHROPIC_API_KEY": "k", "CORTEX_TOKENS": "t"})
    assert set(child_environment(None, (), source)) == ALLOWED


def test_env_beats_env_pass_which_beats_the_inherited_list():
    source = {"PATH": "/bin", "HOME": "/home/me", "X": "from-source"}
    assert child_environment({"HOME": "from-env"}, ["HOME"], source)["HOME"] == "from-env"
    assert child_environment({}, ["HOME"], source)["HOME"] == "/home/me"
    assert child_environment({"PATH": "/mine"}, [], source)["PATH"] == "/mine"


@pytest.mark.parametrize("char", ["\x7f", "\x85", "\x9f", "​", "‏", " ", " ",
                                  "‪", "‮", "⁠", "⁤", "﻿", "\x00", "\n"])
def test_clean_replaces_every_control_and_invisible_character(char):
    assert clean(f"a{char}b") == "a b"


def test_clean_keeps_ordinary_text_and_trims_the_ends():
    assert clean("  héllo 日本  ") == "héllo 日本"
    assert clean("x" * 10, 4) == "xxxx..."


def test_a_tool_name_that_is_not_plain_ascii_travels_as_base64_in_the_routing_header():
    from cortex.adapters.mcp_client import _header_value      # McpBrain only passes ASCII names today
    assert _header_value("search") == "search"
    encoded = "=?base64?" + base64.b64encode("caf\u00e9".encode()).decode() + "?="
    assert _header_value("caf\u00e9") == encoded
    assert _header_value("=?x").startswith("=?base64?") and _header_value("a\nb").startswith("=?base64?")


# ── origins, scores, limits (canned data) ────────────────────────────────


@pytest.mark.parametrize("prefix,expected", [("gb", "gb/a/b"), ("gb/", "gb/a/b"), ("gb///", "gb/a/b"),
                                             ("a/b", "a/b/a/b")])
def test_the_origin_prefix_is_joined_with_exactly_one_slash(prefix, expected):
    assert stubbed([{"slug": "a/b", "text": "t"}], origin_prefix=prefix).search("q")[0].origin \
        == expected


def test_a_row_without_a_usable_origin_gets_the_tool_name_and_a_boolean_is_not_one():
    rs = stubbed([{"slug": True, "text": "one"}, {"text": "two"}]).search("q")
    assert [r.origin for r in rs] == ["remote/search", "remote/search"]


def test_result_ids_default_to_the_origin_and_the_row_index():
    rows = [{"slug": "people/alice", "text": "one"}, {"slug": "people/alice", "text": "two"},
            {"slug": "x", "text": "three", "id": "given-7"}]
    assert [r.id for r in stubbed(rows).search("q")] == [
        "remote/people/alice#0", "remote/people/alice#1", "given-7"]


@pytest.mark.parametrize("score", ["high", float("nan"), float("inf"), None, [1], True])
def test_a_row_whose_only_score_is_unusable_is_no_match_even_alone(score):
    # With no other scored row the "no scores at all" default (1.0) must not apply:
    # the row did claim a score, and it is not a number.
    assert stubbed([{"slug": "a", "text": "t", "score": score}]).search("q")[0].score == 0.0


def test_a_row_without_a_score_among_scored_rows_is_no_match_not_a_perfect_one():
    rows = [{"slug": "a", "text": "scored", "score": 0.9}, {"slug": "b", "text": "not scored"}]
    assert [r.score for r in stubbed(rows).search("q")] == [0.9, 0.0]


def test_scores_are_floats():
    r = stubbed([{"slug": "a", "text": "t", "score": 2}]).search("q")[0]
    assert r.score == 2.0 and isinstance(r.score, float)


def test_the_passage_limit_is_twenty_thousand_characters():
    exact, over = "x" * 20_000, "x" * 20_001
    a, b = stubbed([{"slug": "a", "text": exact}, {"slug": "b", "text": over}]).search("q")
    assert len(a.text) == 20_000 and "truncated" not in a.metadata
    assert len(b.text) == 20_000 and b.metadata["truncated"] is True
    assert stubbed([{"slug": "a", "text": "x" * 70_000}]).search("q")[0].text == "x" * 20_000


def test_at_most_one_hundred_rows_are_read_whatever_the_limit():
    rows = [{"slug": f"r{i}", "text": f"row {i}", "score": 1.0 / (i + 1)} for i in range(150)]
    got = stubbed(rows).search("q", 1000)
    assert len(got) == 100 and got[-1].text == "row 99"


def test_nesting_of_the_fixed_arguments_is_limited():
    def nested(n):
        value = 1
        for _ in range(n):
            value = {"a": value}
        return value
    McpBrain(command=["x"], tool="t", arguments=nested(8))
    with pytest.raises(ValueError, match="too deeply"):
        McpBrain(command=["x"], tool="t", arguments=nested(9))


def test_option_bounds():
    with pytest.raises(ValueError, match="limit"):
        McpBrain(command=["x"], tool="t", limit_arg="limit", arguments={"limit": 3})
    McpBrain(command=["x"], tool="t", max_response_bytes=64 << 20, timeout_s=86_400,
             connect_timeout_s=86_400)
    for kw in ({"max_response_bytes": (64 << 20) + 1}, {"max_response_bytes": 0},
               {"timeout_s": 86_401}, {"connect_timeout_s": 86_401}):
        with pytest.raises(ValueError):
            McpBrain(command=["x"], tool="t", **kw)


def test_the_defaults_are_the_documented_ones():
    b = McpBrain(command=["x"], tool="t")
    assert (b.timeout_s, b.failure_threshold, b.cooldown_s) == (5.0, 3, 30.0)
    assert b.trust is Trust.EXTERNAL and b.allow_writes is False and b.check_tool is True
    assert b.origin_prefix is None and b.limit_arg is None and b.query_arg == "query"
    assert b._client.connect_timeout_s == 30.0 and b._client.mode == "handshake"
    assert DEFAULT_MAX_MESSAGE_BYTES == 2 * 1024 * 1024
    assert McpBrain(command=["x"], tool="t", failure_threshold=0).failure_threshold == 1


def test_a_tool_marked_destructive_alone_is_refused_and_an_unrelated_annotation_is_not():
    def tool(notes):
        return [{"name": "search", "annotations": notes,
                 "inputSchema": {"type": "object", "properties": {"query": {}}}}]
    with pytest.raises(McpMappingError, match="changes things"):
        stubbed(tools=tool({"destructiveHint": True})).search("q")
    with pytest.raises(McpMappingError, match="changes things"):
        stubbed(tools=tool({"readOnlyHint": False})).search("q")
    for notes in ({"title": "Search"}, {"readOnlyHint": True}, {"readOnlyHint": True,
                                                                 "destructiveHint": False}, {}):
        assert stubbed(tools=tool(notes)).search("q")
    assert stubbed(tools=tool({"readOnlyHint": False, "destructiveHint": True}),
                   allow_writes=True).search("q")


def test_without_the_tool_list_nothing_about_the_tool_is_checked():
    # check_tool = false skips the list, so the write refusal goes with it. That is the
    # documented trade for a server that lists fewer tools than it answers.
    brain = stubbed(tools=[{"name": "search", "annotations": {"readOnlyHint": False}}],
                    check_tool=False)
    assert brain.search("q")


def test_a_required_limit_counts_as_given_when_limit_arg_is_set():
    schema = {"type": "object", "properties": {"query": {}, "limit": {}},
              "required": ["query", "limit"]}
    brain = stubbed(tools=[{"name": "search", "inputSchema": schema}], limit_arg="limit")
    assert brain.search("q", 3)
    assert brain._client.calls[0][1] == {"query": "q", "limit": 3}
    with pytest.raises(McpMappingError, match="requires limit"):
        stubbed(tools=[{"name": "search", "inputSchema": schema}]).search("q")


def test_the_error_that_lists_the_servers_tools_lists_at_most_twelve():
    tools = [{"name": f"tool-{i:02d}", "inputSchema": {}} for i in range(30)]
    with pytest.raises(McpMappingError) as e:
        stubbed(tools=tools).search("q")
    listed = str(e.value).split("it offers: ")[1].split(", ")
    assert listed == [f"tool-{i:02d}" for i in range(12)]


def test_a_limit_below_one_is_sent_and_applied_as_one(make):
    rs = make("echo", limit_arg="limit").search("q", 0)
    assert json.loads(rs[0].text) == {"limit": 1, "query": "q"} and len(rs) == 1


def test_remote_metadata_is_bounded_and_one_line(make):
    meta = make("badtype").search("q")[0].metadata["remote"]
    assert set(meta) == {"type", "trust_tier"}
    assert all(len(v) <= 83 and "\n" not in v for v in meta.values())


# ── what a server may say about itself ───────────────────────────────────


@pytest.mark.parametrize("version", ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"])
def test_each_handshake_revision_the_server_may_pick_is_accepted(make, version):
    b = make(env={"GAP_VERSION": version})
    assert b.search("q")
    assert b.status()["protocol"] == version


def test_a_revision_the_client_does_not_speak_is_refused_without_echoing_it_whole(make):
    b = make(env={"GAP_VERSION": "A" * 100})
    with pytest.raises(McpProtocolError, match="does not") as e:
        b.search("q")
    assert "A" * 41 not in str(e.value) and "\n" not in str(e.value)


def test_server_info_keeps_only_a_bounded_name_and_version(make):
    b = make("info_extra")
    b.search("q")
    info = b.status()["server"]
    assert set(info) == {"name", "version"} and len(info["name"]) <= 83


def test_initialize_names_this_client_and_declares_nothing(make):
    b = make()
    b.search("q")
    init = received(b)[0]["params"]
    assert init["clientInfo"]["name"] == "cortex" and init["clientInfo"]["version"]
    assert init["capabilities"] == {}


# ── tool list handling ───────────────────────────────────────────────────


def test_at_most_twenty_pages_of_the_tool_list_are_read(make):
    b = make("endless_pages")
    with pytest.raises(McpMappingError, match="no tool 'search'"):
        b.search("q")
    cursors = [m["params"].get("cursor") for m in received(b) if m.get("method") == "tools/list"]
    assert cursors == [None] + ["more"] * 19


def test_the_tool_list_is_read_once_per_connection(make):
    b = make()
    b.search("one")
    b.search("two")
    assert methods(b).count("tools/list") == 1
    b._client.find_tool("search")
    assert methods(b).count("tools/list") == 1


def _restart_then_search_twice(make, tmp_path):
    flip = tmp_path / "now-writes"
    b = make(env={"GAP_WRITES_FILE": str(flip)})
    assert b.search("q")
    flip.write_text("")                                # the (restarted) server now marks it as writing
    old = b._client._conn
    old._proc.kill()
    assert wait_for(lambda: old.broken)
    outcomes = []
    for _ in range(2):
        try:
            b.search("q")
            outcomes.append("called")
        except McpMappingError as e:
            assert "changes things" in str(e)
            outcomes.append("refused")
    assert methods(b).count("initialize") == 2
    return outcomes


def test_the_tool_is_checked_again_once_the_connection_has_been_made_again(make, tmp_path):
    assert _restart_then_search_twice(make, tmp_path)[-1] == "refused"


def test_the_first_call_after_a_restart_is_checked_against_the_new_server(make, tmp_path):
    assert _restart_then_search_twice(make, tmp_path)[0] == "refused"


def test_a_connection_that_was_replaced_is_closed(make):
    b = make()
    b.search("q")
    old = b._client._conn
    old._proc.kill()
    assert wait_for(lambda: old.broken)
    assert b.search("q")
    assert b._client._conn is not old
    assert wait_for(lambda: old._closed and old._proc.stdout.closed)


# ── limits on the wire ───────────────────────────────────────────────────


def test_a_request_over_256_kib_is_refused_before_it_is_sent(make):
    b = make()
    with pytest.raises(McpClientError, match="too large"):
        b.search("x" * 300_000)
    assert "tools/call" not in methods(b)
    assert b.search("small")                           # and the connection is fine


def test_at_most_sixty_four_calls_wait_on_one_process(make):
    b = make()
    b.search("warm up")
    conn = b._client._conn
    dummies = {-i: types.SimpleNamespace(event=threading.Event(), message=None)
               for i in range(1, 64)}
    conn._pending.update(dummies)                       # 63 waiting: one more is fine
    assert conn.request("ping", {}, 5.0)["error"]["code"] == -32601
    conn._pending.update({-64: types.SimpleNamespace(event=threading.Event(), message=None)})
    with pytest.raises(McpBusyError):
        conn.request("ping", {}, 5.0)
    for key in list(conn._pending):
        conn._pending.pop(key)


def test_max_response_bytes_is_the_limit_of_one_message(make):
    small = make("sized", env={"GAP_SIZE": str(1_500_000)}, max_response_bytes=1 << 20)
    with pytest.raises(McpConnectionError, match="larger than the limit"):
        small.search("q")
    big = make("sized", env={"GAP_SIZE": str(3_000_000)}, max_response_bytes=4 << 20)
    assert len(big.search("q")[0].text) == 20_000      # a 3 MB answer, cut to the passage limit
    default = make("sized", env={"GAP_SIZE": str(3_000_000)})
    with pytest.raises(McpConnectionError, match="larger than the limit"):
        default.search("q")                             # the default is 2 MiB


def test_a_message_of_exactly_the_limit_is_read_and_one_byte_more_is_not(make):
    ok = make("exact", env={"GAP_EXACT": "2000"}, max_response_bytes=2000)
    assert len(ok.search("q")) == 1
    over = make("exact", env={"GAP_EXACT": "2001"}, max_response_bytes=2000)
    with pytest.raises(McpConnectionError, match="larger than the limit"):
        over.search("q")


def test_a_broken_connections_process_is_ended_at_once(make):
    b = make("exact", env={"GAP_EXACT": "3000"}, max_response_bytes=2000)
    with pytest.raises(McpConnectionError):
        b.search("q")
    proc = b._client._conn._proc
    assert wait_for(lambda: proc.poll() is not None, 5)


def test_connect_timeout_s_is_the_time_a_start_may_take(make):
    b = make(env={"GAP_INIT_DELAY": "3"}, connect_timeout_s=0.3, timeout_s=30.0)
    with pytest.raises(McpTimeout):
        b.search("q")
    assert b.status()["consecutive_failures"] == 1      # unlike a slow start within the budget


# ── the conversation ─────────────────────────────────────────────────────


def test_a_server_that_stops_reading_is_replaced_by_a_new_process_not_retried(make):
    b = make("deaf_once")
    with pytest.raises(McpConnectionError, match="stopped reading"):
        b.search("q")
    assert b.search("q")                                # the broken connection is made again
    assert methods(b).count("initialize") == 2


def test_a_closed_brain_does_not_start_its_server_again(make):
    b = make()
    b.search("q")
    b.close()
    with pytest.raises(McpConnectionError, match="closed"):
        b.search("q")
    assert b.log.read_text().count('"pid"') == 1


def test_the_cancel_notification_names_the_call_that_timed_out(make):
    b = make("hang", timeout_s=0.5)
    with pytest.raises(McpTimeout):
        b.search("q")
    assert wait_for(lambda: "notifications/cancelled" in methods(b))
    call = next(m for m in received(b) if m.get("method") == "tools/call")
    cancel = next(m for m in received(b) if m.get("method") == "notifications/cancelled")
    assert cancel["params"]["requestId"] == call["id"] and cancel["params"]["reason"]
    assert "id" not in cancel                           # a notification, not a request


def test_a_timed_out_call_leaves_nothing_pending(make):
    b = make("hang", timeout_s=0.5)
    with pytest.raises(McpTimeout):
        b.search("q")
    assert b._client._conn._pending == {}


def test_a_request_from_the_server_with_a_boolean_id_is_not_answered(make):
    b = make("boolid")
    assert b.search("q")
    barrier(b)
    assert not [m for m in received(b) if m.get("id") is True]


def test_a_server_request_that_reuses_our_id_is_answered_and_is_not_taken_for_the_answer(make):
    b = make("collide")
    assert [r.origin for r in b.search("q")] == ["remote/people/alice", "remote/notes/acme"]
    barrier(b)
    call = next(m for m in received(b) if m.get("method") == "tools/call")
    replies = [m for m in received(b) if m.get("id") == call["id"] and "method" not in m]
    assert replies and replies[0]["result"] == {}       # our answer to its ping


def test_deeply_nested_junk_on_stdout_is_skipped_not_fatal(make):
    assert make("deepjson").search("q")


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_an_answer_with_an_id_that_cannot_be_ours_is_ignored(make):
    assert make("listid").search("q")


# ── ending the process ───────────────────────────────────────────────────


def test_close_lets_a_polite_server_finish_before_any_signal(make, tmp_path):
    b = make("eof_marker,term_marker")
    b.search("q")
    b.close()
    assert (tmp_path / "eof").exists() and not (tmp_path / "term").exists()


def test_close_terminates_before_it_kills(make, tmp_path):
    b = make("ignore_eof,term_marker")                  # does not stop at end of input
    b.search("q")
    b.close()
    assert (tmp_path / "term").exists()                 # SIGTERM reached it and it could clean up


def test_close_wakes_a_call_that_is_waiting(make):
    b = make("hang", timeout_s=60.0)
    outcome = []

    def call():
        try:
            b.search("q")
        except McpClientError as e:
            outcome.append(e)

    t = threading.Thread(target=call, daemon=True)
    t.start()
    assert wait_for(lambda: "tools/call" in methods(b))
    b.close()
    t.join(10)
    assert not t.is_alive() and len(outcome) == 1 and isinstance(outcome[0], McpConnectionError)


def test_close_closes_the_pipes_it_read_from(make):
    b = make()
    b.search("q")
    proc = b._client._conn._proc
    b.close()
    assert wait_for(lambda: proc.stdout.closed and proc.stderr.closed and proc.stdin.closed)


def test_a_brain_closed_while_its_server_is_starting_leaves_no_process(make):
    b = make(env={"GAP_INIT_DELAY": "1"}, connect_timeout_s=30.0)
    t = threading.Thread(target=lambda: _quiet(lambda: b.search("q")), daemon=True)
    t.start()
    assert wait_for(lambda: b.log.exists() and '"pid"' in b.log.read_text())
    pid = json.loads(b.log.read_text().splitlines()[0])["pid"]
    b.close()
    t.join(15)
    assert not t.is_alive() and wait_for(lambda: not alive(pid), 5)


def _quiet(fn):
    try:
        fn()
    except McpClientError:
        pass


def test_the_server_runs_in_the_directory_it_is_given(make, tmp_path):
    where = tmp_path / "elsewhere"
    where.mkdir()
    assert make("cwd", cwd=str(where)).search("q")[0].text == str(where.resolve())


# ── the circuit breaker, on a fake clock ─────────────────────────────────


class Clock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(mcp_brain_module, "time", types.SimpleNamespace(monotonic=c.monotonic))
    return c


def failing(threshold=2, cooldown=30.0, error=None):
    brain = stubbed(failure_threshold=threshold, cooldown_s=cooldown)
    brain._client.result = error or McpConnectionError("down")
    return brain


def test_the_rest_lasts_exactly_cooldown_s(clock):
    b = failing()
    for _ in range(2):
        with pytest.raises(McpConnectionError):
            b.search("q")
    clock.now += 29.0
    with pytest.raises(McpClientError, match="suspended after repeated failures"):
        b.search("q")
    assert len(b._client.calls) == 2                      # the server was not asked
    clock.now += 1.5                                      # 30.5 s after the second failure
    with pytest.raises(McpConnectionError):               # the trial call goes through
        b.search("q")
    assert len(b._client.calls) == 3


def test_status_follows_the_clock(clock):
    b = failing()
    for _ in range(2):
        with pytest.raises(McpConnectionError):
            b.search("q")
    assert b.status()["suspended"] is True and b.status()["ok"] is False
    clock.now += 31
    st = b.status()
    assert st["suspended"] is False and st["ok"] is True and st["consecutive_failures"] == 2


def test_only_one_trial_call_goes_through_at_a_time(clock):
    b = failing()
    for _ in range(2):
        with pytest.raises(McpConnectionError):
            b.search("q")
    clock.now += 31
    entered, release = threading.Event(), threading.Event()
    stub = b._client

    def slow_call(name, arguments, timeout_s):
        stub.calls.append((name, arguments))
        entered.set()
        release.wait(10)
        return rows_result([{"slug": "a", "text": "ok"}])

    stub.call_tool = slow_call
    out = []
    t = threading.Thread(target=lambda: out.append(b.search("q")), daemon=True)
    t.start()
    assert entered.wait(10)
    n = len(stub.calls)
    with pytest.raises(McpClientError, match="trial call is under way"):
        b.search("q")
    assert len(stub.calls) == n
    release.set()
    t.join(10)
    assert out and b.status()["consecutive_failures"] == 0


def test_a_start_that_is_not_finished_does_not_use_up_the_trial_call(clock):
    b = failing()
    for _ in range(2):
        with pytest.raises(McpConnectionError):
            b.search("q")
    clock.now += 31
    b._client.result = McpStarting("still starting")
    with pytest.raises(McpStarting):
        b.search("q")
    assert b.status()["consecutive_failures"] == 2        # not counted
    b._client.result = rows_result([{"slug": "a", "text": "ok"}])
    assert b.search("q")                                  # the slot was given back


def test_a_failed_trial_starts_a_new_rest_and_the_next_trial_is_allowed(clock):
    b = failing(threshold=1, cooldown=10.0)
    with pytest.raises(McpConnectionError):
        b.search("q")
    for _ in range(3):
        clock.now += 11
        with pytest.raises(McpConnectionError):            # a trial each time, never "under way"
            b.search("q")
        with pytest.raises(McpClientError, match="suspended after repeated"):
            b.search("q")


def test_reset_ends_a_suspension(clock):
    b = failing()
    for _ in range(2):
        with pytest.raises(McpConnectionError):
            b.search("q")
    b.reset()
    b._client.result = rows_result([{"slug": "a", "text": "ok"}])
    assert b.search("q") and b.status()["consecutive_failures"] == 0
