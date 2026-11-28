"""MCP over stdio: the line protocol, concurrency, cancellation, shutdown, and
the guarantee that nothing but protocol messages reaches stdout."""
import io
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from cortex import Router, Trust, principal_allowlist
from cortex.adapters import KgBrain, LocusBrain, OmpaBrain
from cortex.adapters.base import Brain, Result
from cortex.interfaces import mcp_stdio
from cortex.interfaces.mcp_protocol import McpServer

INIT = {"jsonrpc": "2.0", "id": 0, "method": "initialize",
        "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                   "clientInfo": {"name": "t", "version": "1"}}}


def line(message) -> bytes:
    return json.dumps(message).encode() + b"\n"


def call_msg(i, query="Alice Acme", **arguments):
    return {"jsonrpc": "2.0", "id": i, "method": "tools/call",
            "params": {"name": "recall", "arguments": {"query": query, **arguments}}}


class Slow(Brain):
    name, trust, competence = "locus", Trust.INTERNAL, {"factual": 0.9}

    def __init__(self):
        self.started, self.release = threading.Event(), threading.Event()

    def search(self, query, limit=5):
        self.started.set()
        self.release.wait(5)
        return [Result(id="s", text="slow", score=1.0, origin="docs/s")]


class Client:
    """A client on the other end of two OS pipes, with `run` in a thread."""

    def __init__(self, router, **kw):
        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        self.to_server = os.fdopen(in_w, "wb", buffering=0)
        self.from_server = os.fdopen(out_r, "rb")
        self.error = []
        self.clean = None

        def target():
            stdin, stdout = os.fdopen(in_r, "rb"), os.fdopen(out_w, "wb")
            try:
                self.clean = mcp_stdio.run(McpServer(router), stdin, stdout, **kw)
            except BaseException as e:  # pragma: no cover
                self.error.append(e)
            finally:
                for stream in (stdin, stdout):
                    try:
                        stream.close()
                    except OSError:   # the client's end is gone: nothing to flush to
                        pass

        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()

    def send(self, *messages):
        for m in messages:
            self.to_server.write(m if isinstance(m, bytes) else line(m))

    def read(self):
        raw = self.from_server.readline()
        return json.loads(raw) if raw else None

    def close(self, wait=5):
        self.to_server.close()
        self.thread.join(wait)
        assert not self.thread.is_alive(), "run() did not return after end of input"
        assert not self.error, self.error


@pytest.fixture
def router():
    r = Router({"locus": LocusBrain(), "ompa": OmpaBrain(), "kg": KgBrain()},
               authorizer=principal_allowlist({"root"}))
    yield r
    r.close()


def test_a_session_over_pipes(router):
    c = Client(router)
    c.send(INIT, {"jsonrpc": "2.0", "method": "notifications/initialized"},
           {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, call_msg(2, limit=2))
    answers = {}
    for _ in range(3):
        a = c.read()
        answers[a["id"]] = a
    assert answers[0]["result"]["protocolVersion"] == "2025-11-25"
    assert answers[1]["result"]["tools"][0]["name"] == "recall"
    assert answers[2]["result"]["structuredContent"]["results"]
    c.close()


def test_blank_lines_and_crlf_are_fine(router):
    c = Client(router)
    c.send(b"\n", b"   \r\n", line(INIT).replace(b"\n", b"\r\n"))
    assert c.read()["id"] == 0
    c.close()


def test_a_malformed_line_is_answered_and_the_next_one_is_served(router):
    c = Client(router)
    c.send(b"this is not json\n", b'{"jsonrpc": "2.0", "id": 1, "method": "ping"}\n',
           b"\xff\xfe\n", b'[1, 2\n', b'{"a": 1e999999999999}\n')
    codes = [c.read() for _ in range(5)]
    parse_errors = [a for a in codes if "error" in a and a["error"]["code"] == -32700]
    assert len(parse_errors) >= 3 and all(a["id"] is None for a in parse_errors)
    assert any(a.get("id") == 1 and a["result"] == {} for a in codes)
    c.close()


def test_a_deeply_nested_line_is_a_parse_error_not_a_crash(router):
    c = Client(router)
    c.send(b"[" * 200000 + b"]" * 200000 + b"\n", {"jsonrpc": "2.0", "id": 1, "method": "ping"})
    first, second = c.read(), c.read()
    assert first["error"]["code"] in (-32700, -32600) and second["result"] == {}
    c.close()


def test_an_oversized_message_is_refused_and_skipped(router):
    c = Client(router)
    big = b'{"jsonrpc":"2.0","id":9,"method":"ping","params":{"x":"' \
          + b"a" * (mcp_stdio.MAX_MESSAGE_BYTES + 10) + b'"}}\n'
    c.send(big, {"jsonrpc": "2.0", "id": 1, "method": "ping"})
    first, second = c.read(), c.read()
    assert first["error"]["code"] == -32600 and "too large" in first["error"]["message"]
    assert second["id"] == 1 and second["result"] == {}
    c.close()


def test_a_slow_call_does_not_hold_up_the_next_request():
    slow = Slow()
    r = Router({"locus": slow})
    try:
        c = Client(r)
        c.send(INIT, call_msg(1, "anything"))
        assert c.read()["id"] == 0
        assert slow.started.wait(5)
        c.send({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        assert c.read()["id"] == 2          # answered while call 1 is still running
        slow.release.set()
        answer = c.read()
        assert answer["id"] == 1 and answer["result"]["isError"] is False
        c.close()
    finally:
        slow.release.set()
        r.close()


def test_cancelling_a_running_call_withholds_its_answer():
    slow = Slow()
    r = Router({"locus": slow})
    try:
        c = Client(r)
        c.send(INIT, call_msg(1, "anything"))
        assert c.read()["id"] == 0
        assert slow.started.wait(5)
        c.send({"jsonrpc": "2.0", "method": "notifications/cancelled",
                "params": {"requestId": 1, "reason": "user"}},
               {"jsonrpc": "2.0", "id": 2, "method": "ping"})
        # The reader answers a ping itself, in order, so this answer proves it
        # has already acted on the cancel: nothing is guessed about timing.
        assert c.read()["id"] == 2
        slow.release.set()                       # now the call finishes, and would answer
        time.sleep(0.3)                          # room for a wrong answer to be written
        c.send({"jsonrpc": "2.0", "id": 3, "method": "ping"})
        assert c.read()["id"] == 3, "the cancelled call must not be answered"
        c.close()
    finally:
        slow.release.set()
        r.close()


def test_cancelling_something_else_changes_nothing(router):
    c = Client(router)
    c.send(INIT, {"jsonrpc": "2.0", "method": "notifications/cancelled",
                  "params": {"requestId": 99}},
           {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": "x"},
           {"jsonrpc": "2.0", "method": "notifications/cancelled"},
           call_msg(1))
    ids = sorted(c.read()["id"] for _ in range(2))
    assert ids == [0, 1]
    c.close()


def test_end_of_input_finishes_calls_in_flight_first():
    slow = Slow()
    r = Router({"locus": slow})
    try:
        c = Client(r)
        c.send(INIT, call_msg(1, "anything"))
        assert c.read()["id"] == 0
        assert slow.started.wait(5)
        c.to_server.close()               # the client is done sending...
        time.sleep(0.1)
        assert c.thread.is_alive()        # ...but the call has not finished
        slow.release.set()
        assert c.read()["id"] == 1        # and is still answered
        c.thread.join(5)
        assert not c.thread.is_alive()
    finally:
        slow.release.set()
        r.close()


def test_run_returns_when_the_client_stops_reading(router):
    c = Client(router)
    c.send(INIT)
    assert c.read()["id"] == 0
    c.from_server.close()                 # client gone: writes now fail
    for i in (1, 2):
        try:
            c.send({"jsonrpc": "2.0", "id": i, "method": "ping"})
        except BrokenPipeError:           # the server may already have stopped listening
            break
    c.thread.join(5)
    assert not c.thread.is_alive()
    assert not c.error
    assert c.clean is False               # it says it stopped because stdout broke


def test_end_of_input_is_a_clean_end(router):
    c = Client(router)
    c.send(INIT)
    assert c.read()["id"] == 0
    c.close()
    assert c.clean is True


def test_many_pipelined_calls_are_all_answered_with_their_own_ids(router):
    c = Client(router, workers=4)
    c.send(INIT)
    for i in range(1, 41):
        c.send(call_msg(i, f"Alice Acme {i % 4}", limit=2))
    seen = set()
    for _ in range(41):
        a = c.read()
        seen.add(a["id"])
        if a["id"]:
            assert a["result"]["isError"] is False
    assert seen == set(range(41))
    c.close()


def test_the_principal_is_fixed_when_the_process_starts(router):
    forced = call_msg(1, gate="force_fanout")
    for principal, allowed in ((None, False), ("alice", False), ("root", True)):
        c = Client(router, principal=principal)
        c.send(INIT, forced)
        answers = {a["id"]: a for a in (c.read(), c.read())}
        assert (answers[1]["result"]["isError"] is False) == allowed, principal
        c.close()


def test_a_tool_call_before_initialize_is_refused_not_served(router):
    c = Client(router)
    c.send(call_msg(1))
    assert c.read()["error"]["code"] == -32600
    c.close()


def test_a_modern_client_over_stdio(router):
    env = {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
                     "io.modelcontextprotocol/clientCapabilities": {}}}
    c = Client(router)
    c.send({"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": env},
           {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "recall", "arguments": {"query": "Alice"}, **env}})
    answers = {a["id"]: a for a in (c.read(), c.read())}
    assert answers[1]["result"]["supportedVersions"][-1] == "2026-07-28"
    assert answers[2]["result"]["resultType"] == "complete"
    c.close()


# ── the real command ─────────────────────────────────────────────────────


def test_the_command_speaks_only_protocol_on_stdout():
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [os.path.join(os.path.dirname(__file__), "..", "src"), os.environ.get("PYTHONPATH", "")])}
    proc = subprocess.Popen([sys.executable, "-m", "cortex", "mcp", "--principal", "root"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=env)
    try:
        out, err = proc.communicate(
            line(INIT) + line(call_msg(1, "Alice Acme")) + line(call_msg(2, "Initech")),
            timeout=30)
    finally:
        proc.kill()
    assert proc.returncode == 0
    lines = out.splitlines()
    assert len(lines) == 3
    parsed = [json.loads(raw) for raw in lines]           # every stdout line is JSON
    assert all(m["jsonrpc"] == "2.0" for m in parsed)
    assert b"serving the demo brains" in err          # logs went to stderr


LOUD = '''
import os, subprocess
from cortex import Trust
from cortex.adapters.base import Brain, Result

class Loud(Brain):
    trust, competence = Trust.INTERNAL, {"factual": 0.9}

    def search(self, query, limit=5):
        print("PRINT-FROM-BRAIN")
        os.system("echo SHELL-STDOUT")
        subprocess.run(["echo", "CHILD-STDOUT"])
        os.write(1, b"RAW-FD-WRITE\\n")
        return [Result(id="l", text="loud", score=1.0, origin="docs/l")]
'''


def test_a_child_process_or_a_raw_write_cannot_reach_the_protocol_stream(tmp_path):
    """Descriptor 1 is the protocol's, so anything that writes to it without
    going through sys.stdout (a subprocess, os.write, native code) must not
    land there."""
    (tmp_path / "loud.py").write_text(LOUD)
    config = tmp_path / "cortex.toml"
    config.write_text('[brains.loud]\nkind = "python"\nclass = "loud:Loud"\n')
    for unbuffered in (False, True):
        # Python buffers sys.stdout when it is a pipe unless told not to, and a
        # buffered print used to be written at exit, after stdout was given
        # back to the protocol. Both modes have to hold.
        env = {k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"}
        env["PYTHONPATH"] = os.pathsep.join(
            [str(tmp_path), os.path.join(os.path.dirname(__file__), "..", "src"),
             os.environ.get("PYTHONPATH", "")])
        if unbuffered:
            env["PYTHONUNBUFFERED"] = "1"
        out = subprocess.run([sys.executable, "-m", "cortex", "mcp", "--config", str(config)],
                             input=line(INIT) + line(call_msg(1, "anything")),
                             capture_output=True, env=env, timeout=30)
        assert out.returncode == 0, out.stderr
        for raw in out.stdout.splitlines():
            assert json.loads(raw)["jsonrpc"] == "2.0", (unbuffered, raw)  # nothing but protocol
        assert len(out.stdout.splitlines()) == 2
        for noise in (b"PRINT-FROM-BRAIN", b"SHELL-STDOUT", b"CHILD-STDOUT", b"RAW-FD-WRITE"):
            assert noise in out.stderr, (unbuffered, noise)          # it went to stderr instead


def test_print_from_inside_the_process_cannot_corrupt_the_stream(monkeypatch, capsys):
    from cortex import __main__ as cli

    class Chatty(Brain):
        name, trust, competence = "locus", Trust.INTERNAL, {"factual": 0.9}

        def search(self, query, limit=5):
            print("DEBUG: searching")             # what a careless brain does
            return [Result(id="c", text="chatty", score=1.0, origin="docs/c")]

    monkeypatch.setattr(cli, "_default_router", lambda: Router({"locus": Chatty()}))
    stdin = io.TextIOWrapper(io.BytesIO(line(INIT) + line(call_msg(1))), encoding="utf-8")
    stdout_buffer = io.BytesIO()
    stdout = io.TextIOWrapper(stdout_buffer, encoding="utf-8")
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stdout", stdout)
    assert cli.main(["mcp"]) == 0
    stdout.flush()
    for raw in stdout_buffer.getvalue().splitlines():
        assert json.loads(raw)["jsonrpc"] == "2.0"
    assert "DEBUG: searching" in capsys.readouterr().err
    assert sys.stdout is stdout                    # and it was put back


def test_workers_must_be_positive():
    from cortex import __main__ as cli
    assert cli.main(["mcp", "--workers", "0"]) == 2


# ── the process around run() ────────────────────────────────────────────────


def _env(extra_path=None):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"}
    parts = [str(extra_path)] if extra_path else []
    parts.append(os.path.join(os.path.dirname(__file__), "..", "src"))
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


HANGS = '''
import time
from cortex import Trust
from cortex.adapters.base import Brain, Result

class Hangs(Brain):
    trust, competence = Trust.INTERNAL, {"factual": 0.9}

    def search(self, query, limit=5):
        time.sleep(25)                      # a brain that does not come back
        return [Result(id="h", text="late", score=1.0, origin="docs/h")]
'''


def test_the_command_exits_when_it_is_done_not_when_a_stuck_brain_finally_returns(tmp_path):
    """The router gives up on a brain that outlives its timeout but cannot stop
    it, and Python waits for every worker thread before it will exit: a brain
    stuck for 25 s kept a finished `cortex mcp` alive for 25 s."""
    (tmp_path / "hangs.py").write_text(HANGS)
    config = tmp_path / "cortex.toml"
    config.write_text('[router]\ntimeout_s = 1\n[brains.h]\nkind = "python"\n'
                      'class = "hangs:Hangs"\n')
    started = time.monotonic()
    out = subprocess.run([sys.executable, "-m", "cortex", "mcp", "--config", str(config)],
                         input=line(INIT) + line(call_msg(1, "anything")), capture_output=True,
                         env=_env(tmp_path), timeout=20)
    took = time.monotonic() - started
    assert out.returncode == 0, out.stderr
    answers = {json.loads(raw)["id"]: json.loads(raw) for raw in out.stdout.splitlines()}
    assert answers[1]["result"]["isError"] is True              # the call WAS answered (a timeout)
    assert "timeout" in answers[1]["result"]["content"][0]["text"]
    assert took < 12, f"waited for the stuck brain: {took:.1f}s"


def _spawn(args, **kw):
    return subprocess.Popen([sys.executable, "-m", "cortex", *args], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_env(), **kw)


def test_sigterm_stops_the_mcp_server_cleanly_and_gives_stdout_back():
    import signal
    proc = _spawn(["mcp"])
    try:
        proc.stdin.write(line(INIT))
        proc.stdin.flush()
        assert json.loads(proc.stdout.readline())["id"] == 0
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(10) == 0
        assert b"Traceback" not in proc.stderr.read()
    finally:
        proc.kill()


def test_a_parent_that_made_our_stdin_non_blocking_does_not_end_the_session():
    """O_NONBLOCK lives on the file description a parent shares with us. An
    empty non-blocking read looks like end of input, and the server used to
    exit after the first quiet moment."""
    read_end, write_end = os.pipe()
    os.set_blocking(read_end, False)
    proc = subprocess.Popen([sys.executable, "-m", "cortex", "mcp"], stdin=read_end,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_env())
    os.close(read_end)
    try:
        time.sleep(1.0)                          # a quiet moment, with nothing to read
        assert proc.poll() is None, "exited during a quiet moment: " + proc.stderr.read().decode()
        os.write(write_end, line(INIT))
        assert json.loads(proc.stdout.readline())["id"] == 0
    finally:
        os.close(write_end)
        proc.wait(10)


def test_closed_standard_streams_are_an_error_message_not_a_traceback():
    code = ("import os, sys; os.close(0); sys.argv = ['cortex', 'mcp']; "
            "sys.path.insert(0, %r); from cortex.__main__ import main; "
            "sys.stdin = None; sys.exit(main(['mcp']))" % os.path.join(os.path.dirname(__file__), "..", "src"))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert out.returncode == 2 and "must be open" in out.stderr and "Traceback" not in out.stderr
