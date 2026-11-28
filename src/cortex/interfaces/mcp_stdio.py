"""MCP over stdio: one JSON-RPC message per line on stdin, answers one per
line on stdout. Started by `cortex mcp`.

This is the transport a desktop agent uses when it launches cortex as a
subprocess. The process belongs to whoever launched it, so there is no
authentication: the principal every call runs as is fixed when the process
starts (`--principal`) and nothing a caller sends can change it.

Behaviour worth knowing:

- stdout carries protocol messages and nothing else. `run` is given the
  stream to write them to; the command line hands it a duplicate of the real
  stdout and points `sys.stdout` at stderr, so a brain that prints cannot
  corrupt the channel. Logs go to stderr.
- Requests that do work run on a small pool, so a slow recall never holds up
  `ping`, a cancellation, or the next request: the reader only reads. A
  `tools/call` runs as one task; a JSON-RPC batch (older revisions only) runs
  as one task too, its members one after another. Everything else is answered
  by the reader, in order. At most `MIN_OUTSTANDING` calls (more with more
  workers) may be waiting for a worker; past that a new one is answered at
  once with a "server busy" error instead of being queued without limit.
- A message longer than 1 MiB is refused with an error and skipped.
- `notifications/cancelled` for a call still running suppresses its answer.
  The recall itself runs to its end: brain calls cannot be interrupted, only
  abandoned at the router's timeout.
- `notifications/cancelled` also stops a call that has not started yet.
- End of input is the shutdown signal: calls in flight are finished and
  answered, then `run` returns. A call that was cancelled is not waited for
  (its brain may still be running; the process exits without it).
"""
from __future__ import annotations

import json
import logging
import select
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import BinaryIO

from .mcp_protocol import (BUSY, INVALID_REQUEST, PARSE_ERROR, McpServer, Session,
                           valid_id, error_response)

log = logging.getLogger("cortex.mcp")

MAX_MESSAGE_BYTES = 1 << 20  # 1 MiB
DEFAULT_WORKERS = 8


class _Writer:
    """Serialises answers onto one stream. Once the stream is gone, every
    later write is dropped and `broken` says so."""

    def __init__(self, stream: BinaryIO):
        self._stream = stream
        self._lock = threading.Lock()
        self.broken = False

    def send(self, message: object) -> None:
        # ASCII-only JSON: it cannot contain a raw newline or a character a
        # line reader might split on, whatever the strings in it hold.
        data = json.dumps(message, separators=(",", ":"), default=str).encode("ascii") + b"\n"
        with self._lock:
            if self.broken:
                return
            try:
                self._stream.write(data)
                self._stream.flush()
            except (OSError, ValueError):
                self.broken = True

    def send_nowait(self, message: object) -> bool:
        """Send if nothing else is being written; else drop it. For progress,
        which is worth nothing late and must never hold up the call it is
        about: a caller waiting here would be waiting behind another answer,
        or on a client that is not reading. So it is also dropped when the
        stream is a pipe that cannot take it now (a line this short is then
        written whole or not at all)."""
        data = json.dumps(message, separators=(",", ":"), default=str).encode("ascii") + b"\n"
        if len(data) > _ATOMIC_PIPE_WRITE:
            return False
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self.broken or not _writable_now(self._stream):
                return False
            try:
                self._stream.write(data)
                self._stream.flush()
            except (OSError, ValueError):
                self.broken = True
                return False
            return True
        finally:
            self._lock.release()


# A write of at most this many bytes to a pipe that is writable does not block
# (POSIX PIPE_BUF is at least 512; 4096 on Linux, and select reports a pipe
# writable only with that much room).
_ATOMIC_PIPE_WRITE = 512


def _writable_now(stream: BinaryIO) -> bool:
    """Whether a short write to `stream` would go through without waiting.
    A stream with no file descriptor (a buffer in a test) always can; one
    whose state cannot be asked is assumed to."""
    try:
        fd = stream.fileno()
    except (AttributeError, OSError, ValueError):
        return True
    try:
        return bool(select.select([], [fd], [], 0)[1])
    except (OSError, ValueError):
        return True


MIN_OUTSTANDING = 256


def run(server: McpServer, stdin: BinaryIO, stdout: BinaryIO, *,
        principal: str | None = None, workers: int = DEFAULT_WORKERS) -> bool:
    """Serve one client until it closes `stdin` or stops reading `stdout`.
    Returns False when it ended because `stdout` broke (the client went away
    without closing `stdin`), True when `stdin` reached its end."""
    writer = _Writer(stdout)
    session = Session()
    workers = max(1, workers)
    limit = max(MIN_OUTSTANDING, workers * 4)
    state = threading.Lock()
    in_flight: set = set()       # ids of tools/call requests not yet answered
    cancelled: set = set()       # ... of those, the ones the client withdrew
    counts = {"tasks": 0, "batches": 0}   # tasks handed to the pool and not finished

    def run_call(payload: dict) -> None:
        request_id = payload["id"]
        try:
            with state:
                if request_id in cancelled:
                    return                    # withdrawn before it began: never run it
            def notify(message: dict) -> None:
                with state:
                    if request_id in cancelled:
                        return                # withdrawn: nothing more about it
                writer.send_nowait(message)

            response = server.handle(payload, session=session, principal=principal,
                                     notify=notify)
            with state:
                withdrawn = request_id in cancelled
            if response is not None and not withdrawn:
                writer.send(response)
        except BaseException:
            # `handle` answers its own failures; this is the last resort so a
            # worker never dies with the request unanswered. (BaseException:
            # nothing a brain or a library raises may leave a caller waiting
            # for ever; an interrupt only ever reaches the main thread.)
            log.exception("MCP stdio worker failed")
            writer.send(error_response(request_id, -32603, "Internal error"))
        finally:
            with state:
                cancelled.discard(request_id)
                in_flight.discard(request_id)
                counts["tasks"] -= 1

    def run_batch(batch: list) -> None:
        try:
            response = server.handle(batch, session=session, principal=principal)
            if response is not None:
                writer.send(response)
        except BaseException:
            log.exception("MCP stdio worker failed")
            writer.send(error_response(None, -32603, "Internal error"))
        finally:
            with state:
                counts["tasks"] -= 1
                counts["batches"] -= 1

    def cancel(payload: dict) -> bool:
        if payload.get("method") != "notifications/cancelled" or "id" in payload:
            return False
        params = payload.get("params")
        request_id = params.get("requestId") if isinstance(params, dict) else None
        with state:
            if valid_id(request_id) and request_id in in_flight:
                cancelled.add(request_id)
        return True

    def dispatch(task, payload, request_id, *, batch: bool) -> None:
        """Hand `payload` to the pool, or answer at once that there is no room."""
        with state:
            full = counts["tasks"] >= limit
            if not full:
                counts["tasks"] += 1
                if batch:
                    counts["batches"] += 1
                else:
                    in_flight.add(request_id)
        if full:
            writer.send(error_response(request_id, BUSY,
                                       "Server busy: too many requests are waiting"))
            return
        pool.submit(task, payload)

    def pending() -> int:
        """Calls that will still be answered: not the cancelled ones."""
        with state:
            return len(in_flight - cancelled) + counts["batches"]

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cortex-mcp")
    try:
        while not writer.broken:
            line = stdin.readline(MAX_MESSAGE_BYTES + 1)
            if not line:
                break
            if len(line) > MAX_MESSAGE_BYTES and not line.endswith(b"\n"):
                _skip_rest_of_line(stdin)
                writer.send(error_response(None, INVALID_REQUEST, "message too large"))
                continue
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line.decode("utf-8"))
            except (ValueError, RecursionError):
                writer.send(error_response(None, PARSE_ERROR, "Parse error"))
                continue
            if isinstance(payload, list):
                dispatch(run_batch, payload, None, batch=True)
                continue
            if isinstance(payload, dict):
                if cancel(payload):
                    continue
                if payload.get("method") == "tools/call" and valid_id(payload.get("id")):
                    dispatch(run_call, payload, payload["id"], batch=False)
                    continue
            response = server.handle(payload, session=session, principal=principal)
            if response is not None:
                writer.send(response)
        # End of input. Calls in flight are finished and answered, but not
        # ones that were cancelled, and this loop (unlike a join) can be
        # interrupted.
        while pending() and not writer.broken:
            time.sleep(0.02)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return not writer.broken


def _skip_rest_of_line(stream: BinaryIO) -> None:
    while True:
        chunk = stream.readline(MAX_MESSAGE_BYTES)
        if not chunk or chunk.endswith(b"\n"):
            return
