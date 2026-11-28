"""cortex's MCP client against servers built with the official MCP Python SDK
(the `conformance` extra): over stdio and HTTP, in all three protocol modes."""
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from cortex.adapters import McpBrain  # noqa: E402
from cortex.adapters.mcp_brain import McpMappingError  # noqa: E402

SDK_SERVER = Path(__file__).with_name("sdk_mcp_server.py")


@pytest.mark.parametrize("protocol", ["handshake", "stateless", "auto"])
def test_the_sdks_server_over_stdio(protocol):
    brain = McpBrain(command=[sys.executable, str(SDK_SERVER)], tool="search", name="sdk",
                     protocol=protocol, limit_arg="limit", timeout_s=30)
    try:
        rs = brain.search("acme", 5)
        assert [(r.origin, r.score) for r in rs] == [("sdk/people/alice", 0.91),
                                                     ("sdk/notes/acme", 0.40)]
        assert brain.status()["server"]["name"] == "sdk-memory"
    finally:
        brain.close()


@pytest.fixture
def sdk_http():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, str(SDK_SERVER), "streamable-http", str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(150):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        proc.terminate()
        proc.wait(10)


@pytest.mark.parametrize("protocol", ["handshake", "stateless", "auto"])
def test_the_sdks_server_over_http(sdk_http, protocol):
    brain = McpBrain(url=sdk_http, endpoint_allowlist=[sdk_http], tool="search", name="sdk",
                     protocol=protocol, limit_arg="limit", timeout_s=30)
    try:
        assert [r.origin for r in brain.search("acme", 5)] == ["sdk/people/alice", "sdk/notes/acme"]
    finally:
        brain.close()


def test_a_tool_the_sdk_marks_as_changing_things_is_refused():
    brain = McpBrain(command=[sys.executable, str(SDK_SERVER)], tool="log_query", name="sdk",
                     timeout_s=30)
    try:
        with pytest.raises(McpMappingError, match="changes things"):
            brain.search("hello")
    finally:
        brain.close()
    brain = McpBrain(command=[sys.executable, str(SDK_SERVER)], tool="log_query", name="sdk",
                     timeout_s=30, allow_writes=True)
    try:
        assert brain.search("hello")[0].text == "hello"
    finally:
        brain.close()


def test_a_tool_without_a_query_argument_says_what_it_takes():
    brain = McpBrain(command=[sys.executable, str(SDK_SERVER)], tool="remember", name="sdk",
                     timeout_s=30)
    try:
        with pytest.raises(McpMappingError, match="no argument 'query'.*text"):
            brain.search("hello")
    finally:
        brain.close()
