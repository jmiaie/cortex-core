"""The JSON `recall` endpoint's handler and the tool definition.

The MCP server proper is `mcp_protocol` (protocol), `mcp_stdio` (stdin/stdout,
`cortex mcp`) and `mcp_http` (`POST /mcp`). This module keeps what `/recall`
and `GET /tools` use: `handle_recall`, which returns the full structured
answer, and `tool_schema`, the tool as an MCP client reads it.
"""
from __future__ import annotations

from ..router.router import Router
from .mcp_protocol import LATEST_HANDSHAKE_VERSION, tool_definition


def tool_schema() -> dict:
    """The `recall` tool definition, as of the newest handshake revision of
    the protocol. `input_schema` repeats `inputSchema` under the name this
    function used before it had the MCP shape; new code should read
    `inputSchema`."""
    tool = tool_definition(LATEST_HANDSHAKE_VERSION)
    return {**tool, "input_schema": tool["inputSchema"]}


def handle_recall(router: Router, args: dict, principal: str | None = None) -> dict:
    """`principal` is who the call runs as. It is a parameter, not a tool
    argument: the transport decides it (for HTTP, from the bearer token), the
    caller of the tool does not."""
    resp = router.recall(
        args["query"],
        limit=args.get("limit", 5),
        gate=args.get("gate", "auto"),
        accuracy_hint=args.get("accuracy_hint"),
        deadline_ms=args.get("deadline_ms"),
        principal=principal,
    )
    return {
        "intent": resp.intent,
        "confidence": resp.confidence,
        "raw_confidence": resp.raw_confidence,
        "gate_signal": resp.gate_signal,
        "principal": resp.principal,
        "escalated": resp.escalated,
        "brains_called": resp.brains_called,
        "latency_ms": resp.latency_ms,
        "results": [
            {"text": r.text, "origin": r.origin, "brain": r.brain,
             "trust": r.metadata.get("trust")}
            for r in resp.results
        ],
        "corroboration": resp.corroboration,
        "conflicts": resp.conflicts,
    }
