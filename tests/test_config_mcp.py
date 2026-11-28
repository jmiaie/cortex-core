"""`kind = "mcp"` in the deployment config: what it accepts and refuses, that
loading starts nothing, and that closing the deployment ends what it started."""
import json
import os
import stat
import sys
import textwrap
from pathlib import Path

import pytest

from cortex.adapters import McpBrain
from cortex.config import ConfigError, load, parse, problems, summarize

SERVER = Path(__file__).with_name("fake_mcp_server.py")
PY = sys.executable
FAKE_LOG = "FAKE_LOG"


def write(tmp_path, text, name="cortex.toml"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(text))
    return path


def brain_toml(extra="", head=None):
    head = head or f'command = [{json.dumps(PY)}, {json.dumps(str(SERVER))}]'
    return f'[brains.remote]\nkind = "mcp"\n{head}\ntool = "search"\n{textwrap.dedent(extra)}\n'


def refused(tmp_path, text):
    path = write(tmp_path, text)
    with pytest.raises(ConfigError) as info:
        parse(path)
    return str(info.value)


def test_a_command_brain_loads_without_starting_anything(tmp_path):
    d = load(write(tmp_path, brain_toml(f'env = {{ FAKE = "", {FAKE_LOG} = "{tmp_path}/log" }}')))
    try:
        brain = d.router.brains["remote"]
        assert isinstance(brain, McpBrain) and d.brain_kinds["remote"] == "mcp"
        assert brain.trust.value == "external" and brain.name == "remote"
        assert not (tmp_path / "log").exists()                 # no process was started
        assert brain._client._conn is None
        assert brain.status()["connected"] is False
    finally:
        d.close()


def test_every_option_is_read(tmp_path):
    d = load(write(tmp_path, brain_toml('''
        query_arg = "query"
        limit_arg = "limit"
        results_path = "results"
        text_field = "chunk_text"
        origin_field = "slug"
        score_field = "score"
        id_field = "slug"
        origin_prefix = "gb/"
        arguments = { space = "work", deep = { a = [1, 2] } }
        protocol = "auto"
        timeout_s = 2.5
        connect_timeout_s = 12
        max_response_bytes = 4096
        allow_writes = true
        check_tool = false
        failure_threshold = 5
        cooldown_s = 7
        trust = "shared"
        lineage = "gbrain"
        env = { A = "1" }
        env_pass = ["HOME"]
        cwd = "."
        [brains.remote.competence]
        factual = 0.7
    ''')))
    try:
        b = d.router.brains["remote"]
        assert (b.limit_arg, b.origin_prefix, b.timeout_s, b.failure_threshold, b.cooldown_s) == (
            "limit", "gb/", 2.5, 5, 7.0)
        assert b.arguments == {"space": "work", "deep": {"a": [1, 2]}}
        assert b.trust.value == "shared" and b.lineage == "gbrain" and b.competence["factual"] == 0.7
        assert b.allow_writes is True and b.check_tool is False
    finally:
        d.close()


def test_a_relative_command_is_found_next_to_the_config_and_made_absolute(tmp_path):
    script = tmp_path / "bin" / "serve"
    script.parent.mkdir()
    script.write_text(f"#!{PY}\nprint('hi')\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    plan = parse(write(tmp_path, brain_toml(head='command = ["bin/serve", "--flag"]')))
    d = plan.build()
    try:
        argv = d.router.brains["remote"]._client._connect.__closure__
        assert any(str(script) in str(c.cell_contents) for c in argv if isinstance(
            c.cell_contents, list))
    finally:
        d.close()


def test_the_working_directory_defaults_to_the_config_directory(tmp_path):
    (tmp_path / "sub").mkdir()
    for extra, expected in (("", tmp_path), ('cwd = "sub"', tmp_path / "sub")):
        d = parse(write(tmp_path, brain_toml(extra))).build()
        try:
            cells = d.router.brains["remote"]._client._connect.__closure__
            assert any(str(expected) == str(c.cell_contents) for c in cells)
        finally:
            d.close()


@pytest.mark.parametrize("text,needle", [
    ('[brains.remote]\nkind = "mcp"\ntool = "search"\n', "exactly one of command"),
    ('[brains.remote]\nkind = "mcp"\ncommand = ["x"]\nurl = "https://a.example/"\ntool = "s"\n',
     "exactly one of command"),
    ('[brains.remote]\nkind = "mcp"\ncommand = ["x"]\n', "needs tool"),
    ('[brains.remote]\nkind = "mcp"\ncommand = ["x"]\ntool = "s"\ntoll = "y"\n',
     "did you mean"),
    ('[brains.remote]\nkind = "mcp"\ncommand = []\ntool = "s"\n', "non-empty"),
    ('[brains.remote]\nkind = "mcp"\ncommand = "gbrain serve"\ntool = "s"\n',
     "list of non-empty strings"),
    ('[brains.remote]\nkind = "mcp"\ncommand = ["x"]\ntool = "bad name"\n', "name of a tool"),
    ('[brains.remote]\nkind = "mcp"\ncommand = ["x"]\ntool = "s"\ntimeout_s = "5"\n', "timeout_s"),
    ('[brains.remote]\nkind = "mcp"\ncommand = ["x"]\ntool = "s"\ntimeout_s = 0\n', "timeout_s"),
    ('[brains.remote]\nkind = "mcp"\ncommand = ["x"]\ntool = "s"\nprotocol = "v2"\n', "protocol"),
    ('[brains.remote]\nkind = "mcp"\ncommand = ["x"]\ntool = "s"\narguments = 5\n', "arguments"),
    ('[brains.remote]\nkind = "mcp"\ncommand = ["x"]\ntool = "s"\narguments = { query = "x" }\n',
     "may not set the query"),
    ('[brains.remote]\nkind = "mcp"\ncommand = ["x"]\ntool = "s"\nmax_response_bytes = 0\n',
     "max_response_bytes"),
    ('[brains.remote]\nkind = "mcp"\ncommand = ["x"]\ntool = "s"\nresults_path = "a..b"\n',
     "results_path"),
    ('[brains.remote]\nkind = "mcp"\ncommand = ["x"]\ntool = "s"\nenv_pass = ["1X"]\n',
     "environment variable name"),
    ('[brains.remote]\nkind = "mcp"\ncommand = ["x"]\ntool = "s"\nenv = { "A B" = "1" }\n',
     "environment variable name"),
])
def test_what_is_refused(tmp_path, text, needle):
    # A command that exists, so the refusal is about the other thing.
    text = text.replace('["x"]', f'[{json.dumps(PY)}]')
    assert needle in refused(tmp_path, text)


def test_a_command_that_is_not_there_is_an_error_now(tmp_path):
    message = refused(tmp_path, brain_toml(head='command = ["no-such-program-xyz"]'))
    assert "not found on PATH" in message and "full path" in message
    message = refused(tmp_path, brain_toml(head='command = ["./missing"]'))
    assert "not an executable file" in message
    (tmp_path / "plain").write_text("not executable")
    assert "not an executable file" in refused(tmp_path, brain_toml(head='command = ["./plain"]'))


def test_a_working_directory_that_is_not_there_is_an_error(tmp_path):
    assert "not a directory" in refused(tmp_path, brain_toml('cwd = "nope"'))


def test_a_secret_cannot_be_written_in_the_file_and_is_never_repeated(tmp_path):
    for name in ("API_KEY", "GITHUB_TOKEN", "db_password", "MY_SECRET", "AUTH_HEADER"):
        message = refused(tmp_path, brain_toml(f'env = {{ {name} = "hunter2-the-value" }}'))
        assert "env_pass" in message and "hunter2" not in message
    # an ordinary variable is fine
    parse(write(tmp_path, brain_toml('env = { GBRAIN_HOME = "/data" }')))


def test_env_pass_reaches_the_server_and_the_value_never_shows_in_output(tmp_path, monkeypatch):
    monkeypatch.setenv("CORTEX_TEST_KEY", "hunter2-the-value")
    d = load(write(tmp_path, brain_toml(
        f'env = {{ FAKE = "env", {FAKE_LOG} = "{tmp_path}/log" }}\n'
        'env_pass = ["CORTEX_TEST_KEY"]')))
    try:
        seen = json.loads(d.router.brains["remote"].search("q")[0].text)
        assert seen["CORTEX_TEST_KEY"] == "hunter2-the-value"
        shown = "\n".join(summarize(d) + problems(d)) + repr(d) + repr(d.router.brains["remote"].status())
        assert "hunter2" not in shown
    finally:
        d.close()


def test_a_url_brain_needs_its_token_variable_to_be_set_and_never_shows_it(tmp_path, monkeypatch):
    text = ('[brains.remote]\nkind = "mcp"\nurl = "https://memory.example/mcp"\ntool = "search"\n'
            'token_env = "CORTEX_TEST_TOKEN"\n')
    monkeypatch.delenv("CORTEX_TEST_TOKEN", raising=False)
    assert "CORTEX_TEST_TOKEN is not set" in refused(tmp_path, text)
    monkeypatch.setenv("CORTEX_TEST_TOKEN", "")
    assert "is not set" in refused(tmp_path, text)
    monkeypatch.setenv("CORTEX_TEST_TOKEN", "tok-hunter2-value")
    d = load(write(tmp_path, text))
    try:
        shown = "\n".join(summarize(d) + problems(d)) + repr(d) + repr(d.router.brains["remote"].status())
        assert "tok-hunter2" not in shown
        assert d.router.brains["remote"].status()["transport"] is None     # not connected yet
    finally:
        d.close()


def test_token_env_must_be_a_name_not_a_token(tmp_path):
    url = '[brains.remote]\nkind = "mcp"\nurl = "https://m.example/mcp"\ntool = "s"\n'
    message = refused(tmp_path, url + 'token_env = "sk-live-1234567890abcdef"\n')
    assert "NAME of an environment variable" in message and "sk-live" not in message.split(
        "not the token")[-1]
    assert "only for url" in refused(tmp_path, brain_toml('token_env = "HOME"'))


@pytest.mark.parametrize("url,needle", [
    ("http://memory.example/mcp", "plain http"),
    ("https://user:pw@memory.example/mcp", "user name"),
    ("memory.example/mcp", "http://"),
    ("https://memory.example/mcp#x", "fragment"),
])
def test_urls_are_checked_at_load(tmp_path, url, needle):
    text = f'[brains.remote]\nkind = "mcp"\nurl = "{url}"\ntool = "s"\n'
    message = refused(tmp_path, text)
    assert needle in message and "pw@" not in message


@pytest.mark.parametrize("extra", ['env = { A = "1" }', 'env_pass = ["HOME"]', 'cwd = "."'])
def test_keys_that_only_a_started_server_uses_are_refused_with_a_url(tmp_path, extra):
    text = ('[brains.remote]\nkind = "mcp"\nurl = "https://memory.example/mcp"\ntool = "s"\n'
            + extra + "\n")
    assert "only for command" in refused(tmp_path, text)


def test_a_loopback_http_url_is_accepted(tmp_path):
    d = load(write(tmp_path, '[brains.remote]\nkind = "mcp"\nurl = "http://127.0.0.1:9/mcp"\n'
                             'tool = "s"\n'))
    d.close()


# ── in a running deployment ──────────────────────────────────────────────


def test_closing_the_deployment_ends_the_server_it_started(tmp_path):
    d = load(write(tmp_path, brain_toml(f'env = {{ FAKE = "", {FAKE_LOG} = "{tmp_path}/log" }}')))
    brain = d.router.brains["remote"]
    resp = d.router.recall("alice")
    assert resp.results and resp.results[0].origin == "remote/people/alice"
    proc = brain._client._conn._proc
    assert proc.poll() is None
    d.close()
    assert proc.poll() is not None


def test_the_summary_says_what_it_calls_and_where(tmp_path):
    d = load(write(tmp_path, brain_toml('origin_prefix = "gb/"')))
    try:
        text = "\n".join(summarize(d))
        assert "brain remote: mcp, trust ceiling external" in text
        assert "calls tool 'search' over stdio, results under 'gb/'" in text
    finally:
        d.close()


def test_a_brain_timeout_longer_than_the_routers_is_flagged(tmp_path):
    d = load(write(tmp_path, brain_toml('timeout_s = 20') + "[router]\ntimeout_s = 5.0\n"))
    try:
        assert any("timeout_s = 20" in line and "router's 5" in line for line in problems(d))
    finally:
        d.close()
    d = load(write(tmp_path, brain_toml('timeout_s = 4') + "[router]\ntimeout_s = 5.0\n"))
    try:
        assert not any("timeout_s" in line for line in problems(d))
    finally:
        d.close()


def test_the_command_line_check_runs_a_real_query_through_it(tmp_path):
    import subprocess
    path = write(tmp_path, brain_toml('env = { FAKE = "" }') + '[gate]\ncheap_tier = ["remote"]\n'
                 '[gate.authoritative]\n')
    out = subprocess.run([PY, "-m", "cortex", "check", "--config", str(path), "--recall", "alice"],
                         capture_output=True, text=True, timeout=60,
                         env={**os.environ, "PYTHONPATH": str(Path(__file__).parent.parent / "src")})
    assert out.returncode == 0, out.stderr
    assert "brain remote: ok, 3 result(s)" in out.stdout
    assert "remote/people/alice" in out.stdout


# ── the commands end what they started ───────────────────────────────────


def _alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def _wait(predicate, seconds=15.0):
    import time
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def _server_pid(log):
    return next((json.loads(line)["pid"] for line in log.read_text().splitlines()
                 if '"pid"' in line), None) if log.exists() else None


def _reap(proc):
    """End a cortex subprocess and release its pipes. (`communicate()` would
    flush a stdin the test already closed, which raises on Python 3.12.)"""
    proc.kill()
    proc.wait()
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        try:
            pipe.close()
        except (OSError, ValueError):
            pass


def _cortex(args):
    import subprocess
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parent.parent / "src")}
    return subprocess.Popen([PY, "-m", "cortex", *args], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)


CALL = ('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25",'
        '"capabilities":{},"clientInfo":{"name":"t","version":"1"}}}\n'
        '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"recall",'
        '"arguments":{"query":"alice"}}}\n')


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="needs /proc")
@pytest.mark.parametrize("how", ["end of input", "sigterm", "sighup"])
def test_cortex_mcp_ends_the_server_it_started(tmp_path, how):
    import signal
    log = tmp_path / "log"
    path = write(tmp_path, brain_toml(f'env = {{ FAKE = "", {FAKE_LOG} = "{log}" }}'))
    proc = _cortex(["mcp", "--config", str(path)])
    try:
        proc.stdin.write(CALL.encode())
        proc.stdin.flush()
        assert _wait(lambda: _server_pid(log) is not None)            # the brain started it
        pid = _server_pid(log)
        proc.stdout.readline()
        assert b"people/alice" in proc.stdout.readline()               # and it answered
        assert _alive(pid)
        if how == "end of input":
            proc.stdin.close()
        else:
            proc.send_signal(signal.SIGTERM if how == "sigterm" else signal.SIGHUP)
        proc.wait(30)
        assert _wait(lambda: not _alive(pid), 10), "the server it started is still running"
    finally:
        _reap(proc)


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="needs /proc")
def test_cortex_serve_ends_the_server_it_started_on_sigterm(tmp_path):
    import signal
    import socket
    import urllib.request
    log = tmp_path / "log"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    path = write(tmp_path, brain_toml(f'env = {{ FAKE = "", {FAKE_LOG} = "{log}" }}'))
    proc = _cortex(["serve", "--config", str(path), "--port", str(port)])
    try:
        def up():
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).read()
                return True
            except OSError:
                return False
        assert _wait(up)
        req = urllib.request.Request(f"http://127.0.0.1:{port}/recall",
                                     data=json.dumps({"query": "alice"}).encode(),
                                     headers={"Content-Type": "application/json"})
        assert b"people/alice" in urllib.request.urlopen(req, timeout=20).read()
        pid = _server_pid(log)
        assert pid and _alive(pid)
        proc.send_signal(signal.SIGTERM)
        proc.wait(30)
        assert _wait(lambda: not _alive(pid), 10), "the server it started is still running"
    finally:
        _reap(proc)


# ── the shipped example ──────────────────────────────────────────────────


def _example_block():
    lines = (Path(__file__).parent.parent / "examples" / "cortex.toml").read_text().splitlines()
    start = lines.index("# [brains.gbrain]")
    block = []
    for line in lines[start:]:
        if not line.startswith("# ") or line.startswith("# a brain of your own"):
            break
        block.append(line[2:])
    return block


def test_the_example_mcp_block_loads_as_a_command_brain_and_as_a_url_brain(tmp_path, monkeypatch):
    block = _example_block()
    assert block[0] == "[brains.gbrain]" and len(block) > 20
    monkeypatch.setenv("GBRAIN_TOKEN", "tok-example-0123456789")
    as_command = [line for line in block if not line.startswith(("url", "token_env"))]
    as_command = [f'command = [{json.dumps(PY)}]' if line.startswith("command") else line
                  for line in as_command]
    as_url = [line for line in block
              if not line.startswith(("command", "env", "cwd"))]       # a started server's keys
    for lines in (as_command, as_url):
        d = load(write(tmp_path, "\n".join(lines) + "\n"))
        try:
            assert d.brain_kinds["gbrain"] == "mcp"
            b = d.router.brains["gbrain"]
            assert b.tool == "search" and b.origin_prefix == "gbrain/" and b.arguments == {
                "space": "work"}
        finally:
            d.close()


def test_cortex_check_says_why_a_brain_failed(tmp_path):
    import subprocess
    path = write(tmp_path, brain_toml('env = { FAKE = "crash_on_call,stderr_before_crash" }')
                 + '[gate]\ncheap_tier = ["remote"]\n[gate.authoritative]\n')
    out = subprocess.run([PY, "-m", "cortex", "check", "--config", str(path), "--recall", "alice"],
                         capture_output=True, text=True, timeout=60,
                         env={**os.environ, "PYTHONPATH": str(Path(__file__).parent.parent / "src")})
    assert out.returncode == 2
    assert "its last error: McpConnectionError" in out.stdout
    assert "fatal: the index is corrupt" in out.stderr            # logged, with what the server said
