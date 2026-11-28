"""A brain that consults another MCP server: cortex as an MCP *client*.

`McpBrain` calls one tool of one server (a retrieval tool: GBrain's `search`
or `recall`, another cortex's `recall`, a tool of your own) with the query,
reads the passages out of the tool's answer, and hands them to the router as
`Result`s like any other brain's.

What the server returns is third-party content, whatever it calls itself:

- The brain's trust ceiling is EXTERNAL unless you set one (a brain over
  something you operate and trust can be `internal`). A remote row's own
  claims about its trust (`trust_tier`, `injection_suspected`, ...) are kept
  in `metadata["remote"]` for people to read; they decide nothing.
- Every origin is put under `origin_prefix` (default `"<brain name>/"`), so a
  remote row named `people/alice` is `gbrain/people/alice` here and cannot
  match a trust rule written for your own `people/*`. Set a trust rule for the
  prefix to say what the whole source is worth.
- Passages are bounded, text is not interpreted, and the router and
  `sanitize` do what they do for any external brain (neutralise, wrap).

The tool should only read. It is called for every query that reaches this
brain, and again if the gate widens the search. A tool whose annotations say
it is not read-only (`readOnlyHint: false`) or is destructive is refused
unless `allow_writes=True`.

Connection: lazily, on the first query. A brain that fails three calls in a
row is skipped for 30 seconds instead of making every query wait for it
(`failure_threshold`, `cooldown_s`). A server that is slow to start has
`connect_timeout_s` to do so, once, separately from the per-call `timeout_s`.
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
import unicodedata
from typing import Any, Mapping, Sequence

from ..sanitize import MAX_ORIGIN_CHARS
from ..trust import Trust
from .base import Brain, Result
from .external import endpoint_allowed
from .mcp_client import (DEFAULT_MAX_MESSAGE_BYTES, MAX_MAX_MESSAGE_BYTES, MODES, HttpConnection,
                         McpBusyError, McpClient, McpClientError, McpStarting, StdioConnection,
                         check_token, check_url, child_environment, clean, valid_env_name)

log = logging.getLogger("cortex.mcp.client")

MAX_PASSAGE_CHARS = 20_000
MAX_ROWS = 100
_RESULT_KEYS = ("results", "rows", "items", "matches", "hits", "passages", "documents", "result")
_TEXT_FIELDS = ("chunk_text", "text", "content", "chunk", "snippet", "body", "excerpt")
_ORIGIN_FIELDS = ("slug", "path", "uri", "url", "source", "id", "origin")
_SCORE_FIELDS = ("score", "relevance", "similarity", "rank_score")
_ID_FIELDS = ("chunk_id", "id")
# What of a remote row is kept, as short scalars, for people reading the
# result. Nothing in it is used to make a decision.
_REMOTE_FIELDS = ("trust_tier", "origin", "type", "source_id", "effective_date", "status",
                  "quoted", "injection_suspected", "superseded", "stale", "provenance")
_TOOL_NAME = re.compile(r"[A-Za-z0-9_.:/-]{1,128}")
_ARGUMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}")
_PATH = re.compile(r"[A-Za-z0-9_-]{1,64}(\.[A-Za-z0-9_-]{1,64}){0,7}")


class McpMappingError(McpClientError):
    """The tool answered, but its answer is not one this brain can read as
    passages (the message says what to set)."""


class McpBrain(Brain):
    max_in_flight = 32          # calls at once to one server; more are refused at once
    name = "mcp"
    trust = Trust.EXTERNAL
    competence = {"factual": 0.6, "conceptual": 0.6, "relational": 0.5,
                  "synthesis": 0.5, "ambiguous": 0.5}

    def __init__(self, *, tool: str, command: Sequence[str] | None = None,
                 url: str | None = None, name: str | None = None,
                 trust: Trust | None = None, lineage: str | None = None,
                 query_arg: str = "query", limit_arg: str | None = None,
                 arguments: Mapping[str, Any] | None = None,
                 results_path: str | None = None, text_field: str | None = None,
                 origin_field: str | None = None, score_field: str | None = None,
                 id_field: str | None = None, origin_prefix: str | None = None,
                 env: Mapping[str, str] | None = None, env_pass: Sequence[str] = (),
                 cwd: str | None = None, token: str | None = None,
                 endpoint_allowlist: Sequence[str] | None = None,
                 protocol: str = "handshake", timeout_s: float = 5.0,
                 connect_timeout_s: float = 30.0,
                 max_response_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
                 allow_writes: bool = False, check_tool: bool = True,
                 failure_threshold: int = 3,
                 cooldown_s: float = 30.0, client: McpClient | None = None):
        if name:
            self.name = name
        if trust is not None:
            self.trust = trust
        if lineage is not None:
            self.lineage = lineage
        super().__init__()
        arguments = check_options(
            tool=tool, command=command, url=url, query_arg=query_arg, limit_arg=limit_arg,
            arguments=arguments, results_path=results_path, env=env, env_pass=env_pass,
            protocol=protocol, timeout_s=timeout_s, connect_timeout_s=connect_timeout_s,
            max_response_bytes=max_response_bytes)
        self.tool = tool
        self.query_arg = query_arg
        self.limit_arg = limit_arg
        self.arguments = arguments
        self.transport = "http" if url is not None else "stdio"
        self.results_path = results_path
        self.text_field, self.origin_field = text_field, origin_field
        self.score_field, self.id_field = score_field, id_field
        self.origin_prefix = origin_prefix
        self.timeout_s = float(timeout_s)
        self.allow_writes = allow_writes
        self.check_tool = check_tool
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_s = float(cooldown_s)
        self.endpoint = url
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(self.max_in_flight)
        self._failures = 0
        self._suspended_until = 0.0
        self._probing = False
        self.last_error: str | None = None      # the last failure, in this module's words

        if client is not None:
            self._client = client
        elif url is not None:
            allowlist = list(endpoint_allowlist or [])
            if not endpoint_allowed(url, allowlist):
                raise ValueError(f"url not allowlisted: {url!r} "
                                 f"(allowlist={allowlist or 'empty'})")
            try:
                check_url(url)
                if token is not None:
                    token = check_token(token)
            except ValueError as e:
                raise ValueError(f"url: {e}" if "token" not in str(e) else str(e)) from None
            self._client = McpClient(
                lambda: HttpConnection(url, token=token, max_message_bytes=max_response_bytes),
                mode=protocol, connect_timeout_s=connect_timeout_s,
                client_version=_package_version())
        else:
            argv = [str(a) for a in command or ()]
            if not argv or not all(argv):
                raise ValueError("command must be a non-empty list of strings")
            child_env = child_environment(env, env_pass)
            self._client = McpClient(
                lambda: StdioConnection(argv, child_env, cwd=cwd,
                                        max_message_bytes=max_response_bytes),
                mode=protocol, connect_timeout_s=connect_timeout_s,
                client_version=_package_version())

    # ── search ───────────────────────────────────────────────────────────

    def search(self, query: str, limit: int = 5) -> list[Result]:
        self._admit()
        if not self._slots.acquire(blocking=False):
            self._release()
            raise McpBusyError("too many calls are already waiting on this server")
        try:
            results = self._search(query, limit)
        except (McpStarting, McpBusyError):
            self._release()                      # not the server's fault: not counted
            raise
        except BaseException as e:
            self._failed(e)
            raise
        finally:
            self._slots.release()
        self._succeeded()
        return results

    def _search(self, query: str, limit: int) -> list[Result]:
        deadline = time.monotonic() + self.timeout_s
        arguments = self._arguments(query, limit, deadline)
        left = max(deadline - time.monotonic(), 0.001)
        result = self._client.call_tool(self.tool, arguments, left)
        if result.get("isError") is True:
            raise McpClientError("the tool reported an error")
        return self._map(result, limit)

    def _arguments(self, query: str, limit: int, deadline: float) -> dict:
        facts = self._facts(deadline)
        arguments = dict(self.arguments)
        arguments[self.query_arg] = query
        if self.limit_arg and facts.get("limit_ok", True):
            arguments[self.limit_arg] = max(1, int(limit))
        return arguments

    def _facts(self, deadline: float) -> dict:
        """What the server's schema says about the tool, checked once while the
        tool list is current: it exists, it takes the query argument as text,
        nothing it requires is missing, it is not marked as writing. The
        checks are a courtesy for a clear error, not a validator: a schema they
        cannot read (a `$ref`, a composition at the root, no `properties`) is
        let through for the server to judge. Skipped with `check_tool=False`."""
        if not self.check_tool:
            # For a server that lists fewer tools than it will answer (GBrain's
            # `--advertise verbs`): the tool is called as configured, with the
            # limit sent if one is named, and no list or annotation is read.
            return {"limit_ok": True}
        # The client keeps what it read of the tool list for as long as that is
        # current (same connection, no list-changed notice, `ttlMs` not run out)
        # and reads it again when it is not, so this is cheap on most calls.
        tool, others, truncated = self._client.find_tool(
            self.tool, max(deadline - time.monotonic(), 0.001))
        if tool is None:
            names = ", ".join(sorted(others)) or "none"
            cut = (" (its list was longer than could be read: set check_tool = false to call "
                   "the tool without looking for it)" if truncated else "")
            raise McpMappingError(f"the server has no tool {self.tool!r}; it offers: {names}{cut}")
        notes = tool.get("annotations")
        if isinstance(notes, dict) and not self.allow_writes:
            # destructiveHint only means something when the tool is not read-only
            if notes.get("readOnlyHint") is not True and (
                    notes.get("readOnlyHint") is False or notes.get("destructiveHint") is True):
                raise McpMappingError(
                    f"tool {self.tool!r} is marked as one that changes things (not "
                    "read-only); a brain calls it on every query. Set allow_writes = true "
                    "only if it is safe to call that often")
        facts: dict[str, Any] = {"limit_ok": True}
        schema = tool.get("inputSchema")
        props = schema.get("properties") if isinstance(schema, dict) else None
        composed = isinstance(schema, dict) and any(
            k in schema for k in ("$ref", "allOf", "anyOf", "oneOf", "not", "if"))
        closed = isinstance(schema, dict) and schema.get("additionalProperties") is False
        if isinstance(props, dict) and not composed and (props or closed):
            if self.query_arg not in props:
                have = ", ".join(sorted(clean(k, 40) for k in props)[:12]) or "none"
                raise McpMappingError(f"tool {self.tool!r} has no argument "
                                      f"{self.query_arg!r}; its arguments are: {have}")
            kind = props[self.query_arg].get("type") if isinstance(props[self.query_arg], dict) \
                else None
            if kind is not None and kind != "string" and not (
                    isinstance(kind, list) and "string" in kind):
                raise McpMappingError(f"tool {self.tool!r} takes {self.query_arg!r} as "
                                      f"{clean(kind, 20)}, not text")
            # An argument the schema does not list may be refused outright (a
            # server that lists a narrower surface to some callers does).
            if self.limit_arg and self.limit_arg not in props:
                facts["limit_ok"] = False
            if closed:
                extra = [k for k in self.arguments if k not in props]
                if extra:
                    raise McpMappingError(f"tool {self.tool!r} does not take: "
                                          + ", ".join(clean(k, 40) for k in extra))
            required = schema.get("required")
            if isinstance(required, list):
                given = {self.query_arg, *self.arguments}
                if self.limit_arg and facts["limit_ok"]:
                    given.add(self.limit_arg)
                missing = [clean(k, 40) for k in required if isinstance(k, str) and k not in given]
                if missing:
                    raise McpMappingError(f"tool {self.tool!r} requires " + ", ".join(missing)
                                          + "; give them under `arguments`")
        return facts

    # ── the answer ───────────────────────────────────────────────────────

    def _map(self, result: dict, limit: int) -> list[Result]:
        prefix = self.origin_prefix if self.origin_prefix is not None else f"{self.name}/"
        blocks = result.get("content")
        blocks = blocks if isinstance(blocks, list) else []
        structured = result.get("structuredContent")
        text_data = _first_json(blocks)
        # The first of the answer's two forms (the structured one, else the JSON
        # in a text block) that holds a list of rows. The official SDK wraps a
        # tool's return value as {"result": ...} in the structured form, and a
        # server may send `{}` there and the real rows as text, so one form
        # with no rows does not rule the other out.
        rows: list | None = None
        for data in (structured, text_data):
            if data is not None:
                rows = _rows(data, self.results_path)
                if rows is not None:
                    break
        out: list[Result] = []
        if rows is None:
            if self.results_path:
                raise McpMappingError(
                    f"tool {self.tool!r} has no list of rows at results_path "
                    f"{self.results_path!r} in its answer")
            passages = [t for t in (_block_text(b) for b in blocks)
                        if t and not _is_json_data(t)]
            if not passages and isinstance(structured, dict) and set(structured) == {"result"} \
                    and isinstance(structured["result"], str) and structured["result"].strip():
                passages = [structured["result"]]          # a tool that returns a string
            if not passages and (structured is not None or text_data is not None):
                raise McpMappingError(
                    f"tool {self.tool!r} answered with data that has no list of rows; set "
                    "results_path to where they are (for example results_path = \"results\")")
            for i, text in enumerate(passages):             # prose: one passage per block
                out.append(self._result(prefix, {"text": text}, i, False))
        else:
            kept = rows[:MAX_ROWS]
            scored = _has_scores(kept, self.score_field)     # once, not once per row
            for i, row in enumerate(kept):
                made = self._result(prefix, row, i, scored)
                if made is not None:
                    out.append(made)
        return [r for r in out if r is not None][:max(1, int(limit))]

    def _result(self, prefix: str, row: object, index: int, scored: bool) -> Result | None:
        if isinstance(row, str):
            row = {"text": row}
        if not isinstance(row, dict):
            return None
        text = _first(row, (self.text_field,) if self.text_field else _TEXT_FIELDS, str)
        if not text or not text.strip():
            return None
        text = _scrub(text)
        if not text.strip():
            return None
        truncated = len(text) > MAX_PASSAGE_CHARS
        if truncated:
            text = text[:MAX_PASSAGE_CHARS]
        raw_origin = _first(row, (self.origin_field,) if self.origin_field else _ORIGIN_FIELDS,
                            (str, int))
        origin = _origin(prefix, raw_origin, self.tool)
        score = _score(row, (self.score_field,) if self.score_field else _SCORE_FIELDS,
                       default=0.0 if scored else 1.0)
        ident = _first(row, (self.id_field,) if self.id_field else _ID_FIELDS, (str, int))
        meta: dict[str, Any] = {"mcp_tool": self.tool}
        remote = {k: _scalar(row[k]) for k in _REMOTE_FIELDS if k in row and _scalar(row[k]) is not None}
        if remote:
            meta["remote"] = remote
        if truncated:
            meta["truncated"] = True
        return Result(id=clean(str(ident), 200) if ident not in (None, "") else f"{origin}#{index}",
                      text=text, score=score, origin=origin, metadata=meta)

    # ── failure handling ─────────────────────────────────────────────────

    def _admit(self) -> None:
        """Refuse at once while the server is being given a rest after repeated
        failures; let one call through to try it when the rest is over."""
        with self._lock:
            now = time.monotonic()
            if self._failures < self.failure_threshold:
                return
            if now < self._suspended_until:
                wait = self._suspended_until - now
                raise McpClientError(f"the server is suspended after repeated failures; "
                                     f"next try in {wait:.0f}s")
            if self._probing:
                raise McpClientError("the server is suspended; a trial call is under way")
            self._probing = True

    def _release(self) -> None:
        with self._lock:
            self._probing = False

    def _succeeded(self) -> None:
        with self._lock:
            self._failures, self._probing = 0, False

    def _failed(self, error: BaseException | None = None) -> None:
        text = None
        if error is not None:
            text = clean(f"{type(error).__name__}: {error}" if isinstance(error, McpClientError)
                         else type(error).__name__, 200)
        with self._lock:
            self._failures += 1
            self._probing = False
            first = self._failures == 1
            tripped = self._failures == self.failure_threshold
            if self._failures >= self.failure_threshold:
                self._suspended_until = time.monotonic() + self.cooldown_s
            if text:
                self.last_error = text
        # The first failure of a streak, and the one that suspends the brain,
        # are warnings (with what the server said on stderr, if it was started
        # here); the ones between are debug, so a down server is not a flood.
        if first or tripped:
            stderr = getattr(self._client, "recent_stderr", lambda: [])()
            log.warning("MCP brain %s: %s%s%s", self.name, text or "a call failed",
                        f"; the server's stderr ended: {' | '.join(stderr)}" if stderr else "",
                        f"; suspended for {self.cooldown_s:g}s after {self._failures} failures in "
                        "a row" if tripped else "")
        else:
            log.debug("MCP brain %s: %s", self.name, text or "a call failed")

    def reset(self) -> None:
        """Forget past failures: the next call tries the server."""
        with self._lock:
            self._failures, self._suspended_until, self._probing = 0, 0.0, False

    # ── the rest of the Brain interface ──────────────────────────────────

    def status(self) -> dict:
        with self._lock:
            suspended = (self._failures >= self.failure_threshold
                         and time.monotonic() < self._suspended_until)
            failures = self._failures
        info = self._client.describe()
        return {"name": self.name, "ok": not suspended, "trust": self.trust.value,
                "backend": "mcp", "tool": self.tool, "suspended": suspended,
                "consecutive_failures": failures, "last_error": self.last_error, **info}

    def close(self) -> None:
        self._client.close()


def check_options(*, tool: object, command: Sequence[str] | None, url: str | None,
                  query_arg: str, limit_arg: str | None, arguments: Mapping[str, Any] | None,
                  results_path: str | None, env: Mapping[str, str] | None,
                  env_pass: Sequence[str], protocol: str, timeout_s: float,
                  connect_timeout_s: float, max_response_bytes: int) -> dict:
    """The structural checks `McpBrain` makes at construction, nothing started
    or reached: raises ValueError saying what is wrong, else returns the
    static arguments as plain JSON data. The config loader calls this too, so
    a file with a wrong value is refused before anything is created."""
    if (command is None) == (url is None):
        raise ValueError("give exactly one of command (start a server) and url (reach one)")
    if command is not None and (not command or not all(isinstance(a, str) and a for a in command)):
        raise ValueError("command must be a non-empty list of strings")
    if not isinstance(tool, str) or not _TOOL_NAME.fullmatch(tool):
        raise ValueError("tool must be the name of a tool: letters, digits and _ . : / -")
    for what, value in (("query_arg", query_arg), ("limit_arg", limit_arg)):
        if value is not None and not _ARGUMENT.fullmatch(value):
            raise ValueError(f"{what} must be an argument name")
    if results_path is not None and not _PATH.fullmatch(results_path):
        raise ValueError("results_path must be keys joined by dots, like results or data.rows")
    if protocol not in MODES:
        raise ValueError("protocol must be one of " + ", ".join(MODES))
    if not 1 <= max_response_bytes <= MAX_MAX_MESSAGE_BYTES:
        raise ValueError(f"max_response_bytes must be 1 to {MAX_MAX_MESSAGE_BYTES}")
    if not (0 < timeout_s <= 86_400 and 0 < connect_timeout_s <= 86_400):
        raise ValueError("timeouts must be positive and at most a day")
    for key in list(env or {}) + list(env_pass):
        if not valid_env_name(key):
            raise ValueError(f"not an environment variable name: {key!r}")
    plain = _plain(dict(arguments or {}))
    if query_arg in plain or (limit_arg and limit_arg in plain):
        raise ValueError("arguments may not set the query or limit argument")
    return plain


# ── mapping helpers ──────────────────────────────────────────────────────


def _plain(value: Any, depth: int = 0) -> Any:
    """`value` if it is JSON data of a sane size and depth, else ValueError."""
    if depth > 8:
        raise ValueError("arguments are nested too deeply")
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("arguments may not hold NaN or infinity")
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v, depth + 1) for v in value]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("argument names must be strings")
            out[k] = _plain(v, depth + 1)
        return out
    raise ValueError(f"arguments may only hold JSON data, not {type(value).__name__}")


def _first_json(blocks: list) -> Any:
    """The first text block that is a JSON object or array, parsed; None if
    there is none."""
    for block in blocks:
        text = _block_text(block)
        if text and text.lstrip()[:1] in ("{", "["):
            try:
                return json.loads(text)
            except (ValueError, RecursionError):
                continue
    return None


def _is_json_data(text: str) -> bool:
    """Whether a text block is a JSON object or array (data, not prose)."""
    if text.lstrip()[:1] not in ("{", "["):
        return False
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return False
    return True


def _block_text(block: object) -> str:
    """The text of a content block: a text block's text, or an embedded text
    resource's. Images, audio and links carry none."""
    if not isinstance(block, dict):
        return ""
    if block.get("type") == "text" and isinstance(block.get("text"), str):
        return block["text"]
    resource = block.get("resource")
    if block.get("type") == "resource" and isinstance(resource, dict) \
            and isinstance(resource.get("text"), str):
        return resource["text"]
    return ""


def _rows(payload: Any, path: str | None) -> list | None:
    """The list of rows in a tool's data: where `path` says, else a bare list,
    else the first of the usual keys that holds a list."""
    if path:
        node = payload
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                return None
            node = node[key]
        return node if isinstance(node, list) else None
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in _RESULT_KEYS:
            if isinstance(payload.get(key), list):
                return payload[key]
    return None


def _first(row: dict, names: Sequence[str | None], kinds: type | tuple) -> Any:
    for name in names:
        if name is None:
            continue
        value = row.get(name)
        if isinstance(value, bool):
            continue
        if isinstance(value, kinds) and value != "":
            return value
    return None


def _has_scores(rows: list, field: str | None) -> bool:
    names = (field,) if field else _SCORE_FIELDS
    return any(isinstance(r, dict) and any(_is_number(r.get(n)) for n in names) for r in rows)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _score(row: dict, names: Sequence[str | None], default: float) -> float:
    """The row's score as a finite float; `default` when it has none; zero (no
    match) when it has one that is not a usable number."""
    for name in names:
        if name is not None and name in row:
            value = row[name]
            if _is_number(value) and math.isfinite(value):
                return float(value)
            return 0.0
    return default


def _origin(prefix: str, raw: object, tool: str) -> str:
    """The origin of a remote row under `prefix`: path segments only, so the
    remote cannot climb out of the prefix (`..`, however it is spelt: full-width
    dots, a space or invisible character after them), look absolute, or carry
    control, invisible or look-alike separator characters; cut at
    MAX_ORIGIN_CHARS."""
    text = "" if raw is None else unicodedata.normalize("NFKC", str(raw)[:MAX_ORIGIN_CHARS * 4])
    text = clean(text, MAX_ORIGIN_CHARS * 2)
    segments = [seg.strip() for seg in re.split(r"[/\\]+", text)]
    body = "/".join(seg for seg in segments if seg.strip(".")) or tool
    return (prefix.rstrip("/") + "/" + body if prefix else body)[:MAX_ORIGIN_CHARS]


# Characters a model could read differently from a person, or that have no
# business in a passage: control characters (but not line breaks and tabs),
# Unicode "tag" characters (which spell out hidden ASCII), bidirectional
# overrides and isolates, lone surrogates and the byte order mark.
_SCRUB = re.compile("[\U000e0000-\U000e007f\ud800-\udfff\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f"
                    "\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")


def _scrub(text: str) -> str:
    return _SCRUB.sub("", text)


def _scalar(value: object) -> object | None:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return value if not isinstance(value, float) or math.isfinite(value) else None
    if isinstance(value, str):
        return clean(value, 80)
    return None


def _package_version() -> str:
    try:
        from importlib.metadata import version
        return version("cortex")
    except Exception:                                         # noqa: BLE001
        return "0"


__all__ = ["McpBrain", "McpMappingError", "check_options", "MAX_PASSAGE_CHARS", "MAX_ROWS"]
