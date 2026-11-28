"""`kind = "mcp"` in the deployment config: what test_config_mcp.py leaves unpinned
(found by mutation testing). Where a test needs to know what the started server
saw (its working directory, how it was named) it asks the server, rather than
looking inside the objects the config built."""
import json
import stat
import sys
import textwrap
from pathlib import Path

import pytest

from cortex import Router
from cortex.adapters.base import Brain
from cortex.config import ConfigError, Deployment, load, parse, problems, summarize
from cortex.trust import Trust

GAP = Path(__file__).with_name("gap_mcp_server.py")
PY = sys.executable


def write(tmp_path, text, name="cortex.toml"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(text))
    return path


def brain_toml(extra="", head=None):
    head = head or f'command = [{json.dumps(PY)}, {json.dumps(str(GAP))}]'
    return f'[brains.remote]\nkind = "mcp"\n{head}\ntool = "search"\n{textwrap.dedent(extra)}\n'


def refused(tmp_path, text):
    with pytest.raises(ConfigError) as info:
        parse(write(tmp_path, text))
    return str(info.value)


# ── what an env table may hold ───────────────────────────────────────────


@pytest.mark.parametrize("name", ["PRIVATE_KEY_PATH", "GBRAIN_CREDENTIALS", "MYAPIKEY", "x_Auth",
                                  "DB_PASSWD", "client_secret"])
def test_more_names_that_look_like_secrets_are_refused(tmp_path, name):
    message = refused(tmp_path, brain_toml(f'env = {{ {name} = "hunter2-the-value" }}'))
    assert "env_pass" in message and "hunter2" not in message


def test_an_env_value_that_is_not_a_plain_short_string_is_refused(tmp_path):
    assert "env" in refused(tmp_path, brain_toml('env = { X = "' + "a" * 5000 + '" }'))
    assert "env" in refused(tmp_path, brain_toml('env = { X = "a\\u0000b" }'))
    assert "env" in refused(tmp_path, brain_toml('env = { X = 5 }'))
    parse(write(tmp_path, brain_toml('env = { X = "' + "a" * 4096 + '" }')))


def test_arguments_may_not_set_the_limit_argument_either(tmp_path):
    assert "may not set the query or limit" in refused(
        tmp_path, brain_toml('limit_arg = "limit"\narguments = { limit = 3 }'))


# ── defaults ─────────────────────────────────────────────────────────────


def test_every_default_is_the_documented_one(tmp_path):
    d = load(write(tmp_path, brain_toml('env = { GAP = "", GAP_MARK_DIR = "%s" }' % tmp_path)))
    try:
        b = d.router.brains["remote"]
        assert (b.timeout_s, b.failure_threshold, b.cooldown_s) == (5.0, 3, 30.0)
        assert b.trust is Trust.EXTERNAL and b.allow_writes is False and b.check_tool is True
        assert b.query_arg == "query" and b.limit_arg is None and b.origin_prefix is None
        assert b._client.mode == "handshake" and b._client.connect_timeout_s == 30.0
        assert b.search("q")
        assert b._client._conn.max_message_bytes == 2097152          # 2 MiB
        assert b._client._conn.argv[0] == PY and not b.lineage
    finally:
        d.close()


def test_a_writing_tool_is_refused_through_the_config_by_default(tmp_path):
    flag = tmp_path / "writes"
    flag.write_text("")
    d = load(write(tmp_path, brain_toml(f'env = {{ GAP_WRITES_FILE = "{flag}" }}')))
    try:
        resp = d.router.recall("q")
        assert resp.brain_outcomes[0]["status"] == "error"
    finally:
        d.close()
    d = load(write(tmp_path, brain_toml(f'allow_writes = true\nenv = {{ GAP_WRITES_FILE = "{flag}" }}')))
    try:
        assert d.router.recall("q").brain_outcomes[0]["status"] == "ok"
    finally:
        d.close()


# ── how the server is started ────────────────────────────────────────────


def test_the_server_starts_in_the_config_directory_unless_cwd_says_otherwise(tmp_path):
    (tmp_path / "sub").mkdir()
    for extra, expected in (("", tmp_path), ('cwd = "sub"', tmp_path / "sub")):
        d = load(write(tmp_path, brain_toml('env = { GAP = "cwd" }\n' + extra)))
        try:
            assert d.router.brains["remote"].search("q")[0].text == str(expected.resolve())
        finally:
            d.close()


def test_a_relative_command_is_resolved_against_the_config_not_the_server_directory(tmp_path):
    (tmp_path / "work").mkdir()
    script = tmp_path / "bin" / "serve"
    script.parent.mkdir()
    script.write_text(f"#!{PY}\nimport os, sys\nos.execv({PY!r}, [{PY!r}, {str(GAP)!r}])\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    d = load(write(tmp_path, brain_toml('cwd = "work"\nenv = { GAP = "cwd" }',
                                        head='command = ["bin/serve"]')))
    try:
        assert d.router.brains["remote"].search("q")[0].text == str((tmp_path / "work").resolve())
    finally:
        d.close()


def test_a_token_variable_that_disappears_between_load_and_build_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("GAP_TEST_TOKEN", "tok-0123456789")
    plan = parse(write(tmp_path, '[brains.remote]\nkind = "mcp"\nurl = "https://m.example/mcp"\n'
                                 'tool = "search"\ntoken_env = "GAP_TEST_TOKEN"\n'))
    monkeypatch.delenv("GAP_TEST_TOKEN")
    with pytest.raises(ConfigError, match="no longer set"):
        plan.build()


# ── what `cortex check` shows ────────────────────────────────────────────


def test_the_summary_shows_the_default_prefix_with_its_slash(tmp_path):
    d = load(write(tmp_path, brain_toml()))
    try:
        assert "calls tool 'search' over stdio, results under 'remote/'" in "\n".join(summarize(d))
    finally:
        d.close()


def test_the_flag_for_a_long_brain_timeout_names_the_brain(tmp_path):
    d = load(write(tmp_path, brain_toml("timeout_s = 20") + "[router]\ntimeout_s = 5.0\n"))
    try:
        assert [line for line in problems(d) if "timeout_s" in line][0].startswith("brain remote: ")
    finally:
        d.close()


def test_a_brain_timeout_equal_to_the_routers_is_not_flagged(tmp_path):
    d = load(write(tmp_path, brain_toml("timeout_s = 5") + "[router]\ntimeout_s = 5.0\n"))
    try:
        assert not any("timeout_s" in line for line in problems(d))
    finally:
        d.close()


# ── closing a deployment ─────────────────────────────────────────────────


class Closing(Brain):
    trust = Trust.EXTERNAL
    competence = {"factual": 0.5}

    def __init__(self, log, label, fail=False):
        super().__init__()
        self.log, self.label, self.fail = log, label, fail

    def search(self, query, limit=5):
        return []

    router = None

    def close(self):
        self.log.append(self.label + (":router stopped" if self.router and self.router._pool._shutdown
                                      else ":router running"))
        if self.fail:
            raise RuntimeError("close failed")


class Sink:
    def __init__(self, log):
        self.log = log

    def close(self):
        self.log.append("sink")


def test_closing_a_deployment_closes_every_brain_even_when_one_fails_and_the_sinks_and_router():
    log = []
    brains = {"a": Closing(log, "a", fail=True), "b": Closing(log, "b")}
    router = Router(brains)
    for brain in brains.values():
        brain.router = router
    d = Deployment(router=router, source=Path("cortex.toml"), _sinks=[Sink(log)])
    d.close()
    # the router is stopped first, then each brain is closed (one failing does not stop the next), then the sinks
    assert log == ["a:router stopped", "b:router stopped", "sink"]
    assert router._pool._shutdown is True


MODULE = '''
from cortex.adapters.base import Brain
from cortex.trust import Trust

class Fine(Brain):
    trust = Trust.EXTERNAL
    competence = {"factual": 0.5}
    def search(self, query, limit=5):
        return []
    def close(self):
        open(%(marker)r + ".fine", "w").close()

class Boom(Fine):
    def __init__(self):
        raise RuntimeError("cannot be created")

class NotABrain:
    def close(self):
        open(%(marker)r + ".notabrain", "w").close()
'''


def test_a_deployment_that_fails_to_build_closes_the_brains_it_made(tmp_path):
    marker = str(tmp_path / "closed")
    module = "closing_brains_a"
    (tmp_path / f"{module}.py").write_text(MODULE % {"marker": marker})
    plan = parse(write(tmp_path, f'[brains.one]\nkind = "python"\nclass = "{module}:Fine"\n'
                                 f'[brains.two]\nkind = "python"\nclass = "{module}:Boom"\n'))
    with pytest.raises(ConfigError, match="could not be created"):
        plan.build()
    assert Path(marker + ".fine").exists()


def test_an_object_that_is_not_a_brain_is_closed_before_the_error(tmp_path):
    marker = str(tmp_path / "closed")
    module = "closing_brains_b"               # a module name of its own: modules are cached by name
    (tmp_path / f"{module}.py").write_text(MODULE % {"marker": marker})
    plan = parse(write(tmp_path, f'[brains.one]\nkind = "python"\nclass = "{module}:NotABrain"\n'))
    with pytest.raises(ConfigError, match="is not a cortex Brain"):
        plan.build()
    assert Path(marker + ".notabrain").exists()
