"""Validation of a recall request, shared by every interface that takes one
(the JSON endpoints, the MCP tool).

Limits: a query of at most 8192 characters, `limit` from 1 to 100.
"""
from __future__ import annotations

import math

MAX_BODY_BYTES = 1 << 20      # 1 MiB, the most any HTTP request body may hold
MAX_QUERY_CHARS = 8192
MAX_LIMIT = 100
MAX_PRINCIPAL_CHARS = 200
_GATES = ("auto", "off", "force_fanout")
_ACCURACY = ("high", "normal")


def valid_principal(name: object) -> bool:
    """Whether `name` can be a principal: 1 to MAX_PRINCIPAL_CHARS printable
    characters with no whitespace. The same rule for a token's owner, a
    tenant, and the principal a stdio server runs as."""
    return (isinstance(name, str) and 0 < len(name) <= MAX_PRINCIPAL_CHARS
            and name == name.strip() and _encodable(name)
            and not any(c.isspace() or not c.isprintable() for c in name))


class BodyError(Exception):
    """A request body that cannot be read: not the JSON in it, but the framing
    (a bad Content-Length, a chunked body that is malformed or too large)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


class BadRequest(ValueError):
    """The request body is not a valid recall request."""


def _encodable(text: str) -> bool:
    """JSON can carry a lone surrogate, which is not text anything downstream
    can hash, log or store."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def parse_recall(body: object) -> dict:
    """Validate a recall request body and return keyword arguments for
    `Router.recall` / `recall_streaming` (including `query`). Unknown fields
    are ignored. Raises `BadRequest`."""
    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    if "query" not in body:
        raise BadRequest("missing required field: query")
    query = body["query"]
    if not isinstance(query, str) or not query.strip() or not _encodable(query):
        raise BadRequest("query must be a non-empty string")
    if len(query) > MAX_QUERY_CHARS:
        raise BadRequest(f"query is longer than {MAX_QUERY_CHARS} characters")

    # `null` means "not given" for every optional field.
    limit = body.get("limit")
    if limit is None:
        limit = 5
    if isinstance(limit, float) and limit.is_integer():
        limit = int(limit)   # 3.0 is an integer in JSON Schema, and clients that build JSON from floats send it
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= MAX_LIMIT:
        raise BadRequest(f"limit must be an integer from 1 to {MAX_LIMIT}")
    gate = body.get("gate")
    if gate is None:
        gate = "auto"
    if gate not in _GATES:
        raise BadRequest(f"gate must be one of {', '.join(_GATES)}")
    accuracy_hint = body.get("accuracy_hint")
    if accuracy_hint is not None and accuracy_hint not in _ACCURACY:
        raise BadRequest(f"accuracy_hint must be one of {', '.join(_ACCURACY)}")
    deadline_ms = body.get("deadline_ms")
    if deadline_ms is not None:
        # JSON as Python reads it can carry NaN and Infinity.
        try:
            ok = _is_number(deadline_ms) and math.isfinite(deadline_ms) and deadline_ms >= 0
        except OverflowError:   # an integer too large to compare as a float
            ok = False
        if not ok:
            raise BadRequest("deadline_ms must be a number of milliseconds, 0 or more")
        if deadline_ms == 0:
            deadline_ms = None  # 0 has always meant "no deadline"
    principal = body.get("principal")
    if principal == "":
        principal = None
    if principal is not None and not (
            isinstance(principal, str) and len(principal) <= MAX_PRINCIPAL_CHARS
            and _encodable(principal)):
        raise BadRequest(f"principal must be a string of at most {MAX_PRINCIPAL_CHARS} characters")
    return {"query": query, "limit": limit, "gate": gate,
            "accuracy_hint": accuracy_hint, "deadline_ms": deadline_ms,
            "principal": principal}
