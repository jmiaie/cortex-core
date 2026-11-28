"""Bearer-token authentication for the HTTP server.

Without it the server accepts any caller. `/recall` then runs with no
principal, and `/recall/stream` takes the principal from the request body, so
a caller there can claim to be any tenant. With it, the principal comes from
the token and nothing else:

    auth = TokenAuth({"acme": "a-long-random-token", "globex": ["t1...", "t2..."]})
    serve(router, auth=auth)

    curl -H "Authorization: Bearer a-long-random-token" ...

What it gives you: each request is tied to the principal its token was
issued to; the authorizer, the cache, telemetry and per-tenant configuration
(`cortex.tenants`) all key on that.

What it does not give you:

- Confidentiality. The stdlib server speaks plain HTTP, so a token sent over
  a network is readable on the wire. Bind to localhost or put TLS in front.
- Lockout. Nothing here slows a caller who guesses; use long random tokens
  (`new_token()`, the constructor refuses short ones). Rate limiting of
  recalls is `cortex.limits`.

Tokens are kept only as SHA-256 digests and compared in constant time. A
configuration file may hold digests instead of tokens (`"sha256:<hex>"`), so
the file itself is not a credential.

The mapping is principal -> token, not the other way round. Error messages
name an entry by its position and never print a key or a value, because a
mapping written the wrong way round has the secret where the name should be.
(The log of a reloaded file does name the principals it added and removed, a
few and cut short, because that is what an operator needs to see; a request
the server logs names its principal too.)

A `TokenAuth` built from a mapping does not change. One built with
`TokenAuth.from_file(path, reload_s=...)` (or `watch()`) follows its file:

- A thread checks the file every `reload_s` seconds by reading it (at most
  1 MiB, opened so that a FIFO or a stuck mount cannot block a request) and
  comparing a hash of what it read, so an edit that keeps the size and the
  modification time is still seen, and no request does any file I/O.
- A file that does not parse, or that holds no token, is ignored: the last good
  tokens stay in force, an error is logged at once and again every minute for
  as long as it stays bad, and `stale` says so. **That means a typo made while
  revoking a leaked token leaves that token valid**: check the file first
  (`cortex check --tokens-file`), and replace it atomically (write a new file
  beside it and rename it over). Emptying the file cannot revoke everything;
  to do that, install a file holding one fresh unissued digest, or stop the
  process.
- `max_stale_s` (off unless set) turns that round after a time: once the file
  has been bad for that long, every token is refused until it is fixed. That
  bounds how long a token revoked in a broken edit stays valid, at the price
  that a broken file becomes an outage (the admin's token is refused too, so
  `/metrics` is as well; `/health` still answers). The limit is checked when
  a token is presented, from what the watcher last saw: a watcher that has
  stopped (`close()`) no longer notices the file going bad, or being fixed.
- Admins that the new file no longer gives a token are dropped with a warning
  instead of rejecting the file, so that the other changes in the same edit
  still apply.
- A request already being served, and an open `/recall/stream`, are not cut
  when their token goes away; the next request is refused.

To rotate a token, give the principal both (`{"acme": [old, new]}`), move the
client over, then drop the old one; with a watched file none of it needs a
restart.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import logging
import secrets
import stat
import threading
import time
import warnings
import weakref
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger("cortex.auth")

MAX_FILE_BYTES = 1 << 20
MAX_RELOAD_S = 3600.0
# The shortest interval `cortex serve` accepts (the library takes any above 0):
# each check reads the whole file, up to 1 MiB.
MIN_RELOAD_S = 0.1
# The shortest a library caller may ask for: below this the watcher is a busy loop.
MIN_WATCH_S = 0.001
# A file that has just changed is read again after this long, and applied only
# if the second read is the same: a writer that is in the middle of rewriting it
# in place would otherwise be read half done, as a mixture of tokens that never
# existed.
SETTLE_S = 0.05
# A file that stays bad is reported again this often.
BAD_FILE_RELOG_S = 60.0
MIN_TOKEN_LENGTH = 16
MAX_PRINCIPAL_LENGTH = 128
_DIGEST_PREFIX = "sha256:"
# Anything that looks like a hash prefix. Only `sha256:` is understood; a
# near miss must not be taken as a literal token, or the string written in
# the file would itself become the credential.
_HASH_PREFIX = re.compile(r"^sha-?\d+:", re.IGNORECASE)


def new_token(nbytes: int = 32) -> str:
    """A fresh random token, URL-safe."""
    return secrets.token_urlsafe(nbytes)


def token_digest(token: str) -> str:
    """The form a token can be stored in: `sha256:<hex>`."""
    return _DIGEST_PREFIX + hashlib.sha256(token.encode("utf-8")).hexdigest()


class TokenAuth:
    """Maps bearer tokens to principals.

    `tokens`: principal -> token, or a list of tokens (for rotation). A value
    may be a digest from `token_digest` instead of the token itself.
    `admins`: principals allowed to read operational endpoints (`/metrics`),
    which expose every tenant's traffic.
    """

    def __init__(self, tokens: Mapping[str, str | Iterable[str]],
                 admins: Iterable[str] = (), min_length: int = MIN_TOKEN_LENGTH):
        entries: list[tuple[bytes, str]] = []
        seen: dict[bytes, str] = {}
        for index, (principal, value) in enumerate(tokens.items(), 1):
            where = f"entry {index} of the tokens mapping"
            if (not isinstance(principal, str) or not principal
                    or principal != principal.strip()
                    or len(principal) > MAX_PRINCIPAL_LENGTH
                    or any(c.isspace() or not c.isprintable() for c in principal)):
                raise ValueError(
                    f"{where}: the key must be a principal name: a non-empty string "
                    f"of at most {MAX_PRINCIPAL_LENGTH} characters with no whitespace "
                    "(the mapping is principal -> token)")
            if isinstance(value, str):
                values = [value]
            elif isinstance(value, (list, tuple, set, frozenset)):
                values = list(value)
            else:
                raise ValueError(f"{where}: the value must be a token or a list of tokens")
            if not values:
                raise ValueError(f"{where}: no token given")
            for token in values:
                digest = self._digest_of(token, where, min_length)
                if seen.setdefault(digest, principal) != principal:
                    raise ValueError(f"{where}: its token is already assigned to "
                                     "another principal")
                entries.append((digest, principal))
        if not entries:
            raise ValueError("TokenAuth needs at least one token")
        admin_set = frozenset(admins)
        if admin_set - {principal for _, principal in entries}:
            raise ValueError("every admin must be a principal that has a token")
        # One tuple, replaced whole when a watched file changes, so a reader
        # that takes it once sees the entries and the admins of one version.
        self._state: tuple[tuple[tuple[bytes, str], ...], frozenset[str]] = (
            tuple(entries), admin_set)
        self._source: _Source | None = None
        self._watcher: threading.Thread | None = None
        self._stop = threading.Event()
        # Reentrant: a listener that is told of a reload may call back into this object.
        self._reload_lock = threading.RLock()
        self._bad: tuple | None = None            # what the file's bad state looks like
        self._bad_logged = 0.0
        self._bad_since = 0.0                     # when the file first went bad
        self._unsettled_since: float | None = None   # ... or first kept changing under us
        self._closed_logged = False
        # Fail closed: with a number here, once the file has been bad for that
        # many seconds every token is refused until it is fixed. None (the
        # default) keeps the last good tokens for as long as it takes.
        self.max_stale_s: float | None = None
        self._on_event: Callable[[dict], None] | None = None
        self.settle_s = SETTLE_S
        self.reloads = 0                          # files applied since the first
        self.reload_failures = 0                  # distinct bad files seen

    @staticmethod
    def _digest_of(token: object, where: str, min_length: int) -> bytes:
        if not isinstance(token, str):
            raise ValueError(f"{where}: a token must be a string")
        if _HASH_PREFIX.match(token):
            digest = b""
            if token[:len(_DIGEST_PREFIX)].lower() == _DIGEST_PREFIX:
                try:
                    digest = bytes.fromhex(token[len(_DIGEST_PREFIX):])
                except ValueError:
                    digest = b""
            if len(digest) != hashlib.sha256().digest_size:
                raise ValueError(f"{where}: not a sha256 digest; expected "
                                 '"sha256:" followed by 64 hex characters')
            return digest
        if len(token) < min_length:
            raise ValueError(
                f"{where}: the token is shorter than {min_length} characters; "
                "use cortex.auth.new_token() (the mapping is principal -> token)")
        if not token.isascii() or any(c.isspace() or not c.isprintable() for c in token):
            # An HTTP header cannot carry anything else, so such a token could
            # never authenticate.
            raise ValueError(f"{where}: the token must be printable ASCII with no whitespace")
        return hashlib.sha256(token.encode("utf-8")).digest()

    @property
    def admins(self) -> frozenset[str]:
        return self._state[1]

    @admins.setter
    def admins(self, value: Iterable[str]) -> None:     # as it was an attribute once
        self._state = (self._state[0], frozenset(value))

    @classmethod
    def from_file(cls, path: str | os.PathLike, *, reload_s: float | None = None,
                  **kwargs) -> "TokenAuth":
        """Load from JSON: `{"tokens": {"acme": "...", ...}, "admins": ["ops"]}`,
        or just the `tokens` object.

        With `reload_s` the file is watched (see `watch`). Without it the
        tokens are read once."""
        if reload_s is not None:
            _check_interval(reload_s)
        path = Path(path)
        raw = _read_regular(path)
        auth, _ = cls._from_bytes(raw, dict(kwargs))
        for problem in _exposure_problems(path, auth._file_tokens):
            warnings.warn(problem, RuntimeWarning, stacklevel=2)
        auth._source = _Source(path, dict(kwargs), hashlib.sha256(raw).digest())
        if reload_s is not None:
            auth.watch(reload_s)
        return auth

    @classmethod
    def _from_bytes(cls, raw: bytes, kwargs: dict, *, lenient_admins: bool = False,
                    ) -> "tuple[TokenAuth, set[str]]":
        """The tokens in the contents of a tokens file, and the admins that
        were left out because they hold no token (only with `lenient_admins`,
        which is how a reload reads a file; a first read refuses them)."""
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, RecursionError, MemoryError) as e:
            raise ValueError(f"not a readable JSON file ({type(e).__name__})") from None
        if not isinstance(data, dict):
            raise ValueError("token file must hold a JSON object")
        if "tokens" in data:
            admins = data.get("admins")
            if admins is None:
                admins = []
            if not isinstance(admins, list) or not all(isinstance(a, str) for a in admins):
                raise ValueError('"admins" must be a list of principal names')
            kwargs.setdefault("admins", admins)
            data = data["tokens"]
            if not isinstance(data, dict):
                raise ValueError('"tokens" must be an object of principal -> token')
        elif "admins" in data:
            # Otherwise "admins" would become a principal whose tokens are the
            # admins' names.
            raise ValueError('"admins" needs the {"tokens": {...}, "admins": [...]} form')
        dropped: set[str] = set()
        if lenient_admins:
            wanted = set(kwargs.pop("admins", ()))
            auth = cls(data, admins=(), **kwargs)
            kept = wanted & {principal for _, principal in auth._state[0]}
            dropped = wanted - kept
            auth._state = (auth._state[0], frozenset(kept))
        else:
            auth = cls(data, **kwargs)
        auth._file_tokens = data
        return auth, dropped

    # ── following the file ───────────────────────────────────────────────

    def watch(self, interval_s: float, on_event: Callable[[dict], None] | None = None) -> None:
        """Follow the file this was loaded from, every `interval_s` seconds,
        on a daemon thread (see the module docstring for what is kept and
        what is dropped). `on_event` is called, on that thread, with a dict
        whose `event` is `"reloaded"` (with `added`, `removed`,
        `dropped_admins`), `"failed"` (with `error`) or `"recovered"`; it must
        not raise. Does nothing if already watching. `close()` stops it."""
        _check_interval(interval_s)
        if self._source is None:
            raise ValueError("only a TokenAuth made by from_file() has a file to watch")
        with self._reload_lock:
            if on_event is not None:
                self._on_event = on_event
            if self._watcher is not None and self._watcher.is_alive():
                return
            # A new Event each time, and a thread that holds the object only
            # weakly: one that was dropped without close() is collected, and its
            # thread ends, instead of reading its file for ever.
            self._stop = stop = threading.Event()
            weakref.finalize(self, stop.set)
            self._watcher = threading.Thread(
                target=_watch, args=(weakref.ref(self), stop, float(interval_s)),
                name="cortex-tokens-reload", daemon=True)
            self._watcher.start()

    def close(self) -> None:
        """Stop watching. The tokens stay as they were."""
        self._stop.set()
        thread = self._watcher
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    @property
    def stale(self) -> bool:
        """True while the file on disk is one that was refused, so the tokens
        in force are not the ones it holds."""
        return self._bad is not None

    def reload_now(self, _stop: threading.Event | None = None) -> bool:
        """Read the file once; True if its tokens replaced the ones in force.
        Never raises."""
        source = self._source
        if source is None:
            return False
        with self._reload_lock:
            try:
                return self._reload(source, _stop)
            except Exception as e:     # nothing a file holds may end the watcher
                self._fail(("unexpected", type(e).__name__), e)
                return False

    def _reload(self, source: "_Source", stop: threading.Event | None = None) -> bool:
        try:
            raw = _read_regular(source.path)
        except Exception as e:
            self._fail(("unreadable", type(e).__name__, str(e)[:80]), e)
            return False
        digest = hashlib.sha256(raw).digest()
        if digest == source.digest:
            self._unsettled_since = None
            if self._bad is None:
                self._closed_logged = False
            self._recover()
            return False
        if self._bad == ("content", digest):
            self._fail(self._bad, None)                       # still the same bad file
            return False
        # Something changed. Let a writer that is mid-way finish, and apply
        # only a file that reads the same twice; otherwise try again next time.
        if self.settle_s:
            time.sleep(self.settle_s)
            try:
                again = hashlib.sha256(_read_regular(source.path)).digest()
            except Exception:
                again = None
            if again != digest:
                # Mid-write, most likely, and the next look will find it whole.
                # But a file that never reads the same twice is never applied:
                # that must not keep the old tokens alive past `max_stale_s`.
                if self._unsettled_since is None:
                    self._unsettled_since = time.monotonic()
                self._note_closed()
                return False
        try:
            new, dropped = self._from_bytes(raw, dict(source.kwargs), lenient_admins=True)
        except Exception as e:
            self._fail(("content", digest), e)
            return False
        if stop is not None and stop.is_set():
            return False                  # closed while this was reading: apply nothing
        before = {principal for _, principal in self._state[0]}
        self._unsettled_since = None
        self._closed_logged = False
        self._state = new._state                              # the swap: one assignment
        source.digest = digest
        self.reloads += 1
        self._recover(quiet=True)
        try:
            self._announce(source, new, before, dropped)
        except Exception:
            # The tokens are in force; what is only said about them must not
            # turn a reload that happened into one reported as refused.
            log.exception("tokens were reloaded, and reporting it failed")
        return True

    def _announce(self, source: "_Source", new: "TokenAuth", before: set[str],
                  dropped: set[str]) -> None:
        after = {principal for _, principal in new._state[0]}
        added, removed = sorted(after - before), sorted(before - after)
        # A warning, so that it shows when the process has not configured
        # logging (`cortex serve` does not): a rotation or revocation is the
        # event an operator waits to see.
        log.warning("tokens reloaded from %s: %d principal(s); added %s, removed %s",
                    source.path, len(after), _names(added), _names(removed))
        for principal in sorted(dropped):
            log.warning("%s is listed as an admin but has no token in the new file; "
                        "dropped from the admins", _printable(principal))
        for problem in _exposure_problems(source.path, new._file_tokens):
            log.warning(problem)
        self._emit({"event": "reloaded", "added": added, "removed": removed,
                    "dropped_admins": sorted(dropped)})

    @property
    def failed_closed(self) -> bool:
        """True while every token is refused because the file has been bad
        for longer than `max_stale_s`."""
        limit = self.max_stale_s
        if limit is None:
            return False
        # Trouble is a file that was refused, or one that has differed from the
        # tokens in force without being applied because it keeps changing
        # (never the same twice): either way the tokens in force are not the
        # file's, and the clock runs from whichever began first.
        unsettled = self._unsettled_since
        if self._bad is not None:
            since = self._bad_since if unsettled is None else min(self._bad_since, unsettled)
        elif unsettled is not None:
            since = unsettled
        else:
            return False
        return time.monotonic() - since >= limit

    def _note_closed(self) -> None:
        if self.failed_closed and not self._closed_logged:
            self._closed_logged = True
            log.error("tokens file %s has not been usable for %g s: every token is refused "
                      "until it is fixed (max_stale_s)",
                      self._source.path if self._source else "?", self.max_stale_s)
            self._emit({"event": "closed"})

    def _fail(self, key: tuple, error: Exception | None) -> None:
        now = time.monotonic()
        first = self._bad != key
        if self._bad is None:
            self._bad_since = now
        self._note_closed()
        if first:
            self.reload_failures += 1
            self._bad, self._bad_logged = key, now
            text = f"{type(error).__name__}: {error}" if error is not None else "unreadable"
            log.error("tokens file %s was not applied (%s); the tokens in force are the last "
                      "good ones, and a token removed from the file is still valid until it "
                      "is fixed%s", self._source.path if self._source else "?", text,
                      "" if self.max_stale_s is None else
                      f" (or, after {self.max_stale_s:g} s of this, no token is accepted)")
            self._emit({"event": "failed", "error": text})
        elif now - self._bad_logged >= BAD_FILE_RELOG_S:
            self._bad_logged = now
            log.error("tokens file %s is still not applied; the tokens in force are the "
                      "last good ones", self._source.path if self._source else "?")

    def _recover(self, quiet: bool = False) -> None:
        if self._bad is None:
            return
        self._bad = None
        self._closed_logged = False
        if not quiet:
            log.warning("tokens file %s is applied again", self._source.path if self._source else "?")
        self._emit({"event": "recovered"})

    def _emit(self, event: dict) -> None:
        callback = self._on_event
        if callback is not None:
            try:
                callback(event)
            except Exception:
                log.exception("a tokens-reload listener raised")

    def authenticate(self, authorization: Optional[str]) -> Optional[str]:
        """The principal for an `Authorization` header value, or None.

        None covers every failure alike (missing, wrong scheme, unknown
        token), so a caller learns nothing about which it was.
        """
        if not isinstance(authorization, str) or self.failed_closed:
            return None
        scheme, _, token = authorization.strip().partition(" ")
        token = token.strip()
        if scheme.lower() != "bearer" or not token or any(c.isspace() for c in token):
            return None
        presented = hashlib.sha256(token.encode("utf-8", "surrogatepass")).digest()
        found: Optional[str] = None
        # Compare against every entry, in constant time each, with no early
        # exit: how long this takes says nothing about which token matched.
        # The entries are read once: a reload in the middle gives this call the
        # old tokens or the new ones, never a mixture.
        entries, _ = self._state
        for digest, principal in entries:
            if hmac.compare_digest(digest, presented):
                found = principal
        return found

    def is_admin(self, principal: Optional[str]) -> bool:
        return principal is not None and principal in self._state[1]

    def principals(self) -> list[str]:
        return sorted({principal for _, principal in self._state[0]})


def _watch(ref: "weakref.ReferenceType[TokenAuth]", stop: threading.Event,
           interval_s: float) -> None:
    """The watcher thread's loop. It holds the `TokenAuth` only weakly, and only
    while it is reading, so a `TokenAuth` nobody holds any more can be
    collected (its finalizer stops this loop)."""
    while not stop.wait(interval_s):
        auth = ref()
        if auth is None:
            return
        auth.reload_now(stop)
        del auth


class _Source:
    """Where a watched `TokenAuth` came from, and what it last applied."""
    __slots__ = ("path", "kwargs", "digest")

    def __init__(self, path: Path, kwargs: dict, digest: bytes) -> None:
        self.path, self.kwargs, self.digest = path, kwargs, digest


def _check_interval(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not MIN_WATCH_S <= value <= MAX_RELOAD_S:
        raise ValueError(f"the reload interval must be a number of seconds from {MIN_WATCH_S:g} "
                         f"to {MAX_RELOAD_S:g} (leave it out to read the file once)")


def _names(principals: list[str]) -> str:
    """Principal names for a log line: a few, each cut short. (A mapping written
    the wrong way round, a token as the name, is accepted: so the names that
    go into a log are limited.)"""
    if not principals:
        return "none"
    shown = ", ".join(_printable(p)[:40] for p in principals[:10])
    return shown + (f" and {len(principals) - 10} more" if len(principals) > 10 else "")


def _printable(text: str) -> str:
    return text if text.isprintable() else repr(text)


def _read_regular(path: str | os.PathLike) -> bytes:
    """The contents of a tokens file: at most MAX_FILE_BYTES, from a regular
    file only. The file is opened without blocking and checked on the open
    descriptor, so a FIFO swapped in for it (or a mount that never answers a
    stat) cannot hold the caller: a device or FIFO has no size to check and
    can block or never end."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as f:
            raw = f.read(MAX_FILE_BYTES + 1)
    finally:
        os.close(fd)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"larger than {MAX_FILE_BYTES} bytes")
    return raw


def _exposure_problems(path: Path, tokens: Mapping) -> list[str]:
    """What is wrong with who can read or write a tokens file. A file holding
    tokens in clear is a credential; digests are not. Whoever can write the
    file can add a token of their own, digests or not."""
    try:
        mode = path.stat().st_mode
    except OSError:
        return []
    problems: list[str] = []
    if os.name == "posix" and mode & stat.S_IWOTH:
        problems.append(f"{path} is writable by every user, so anyone on the machine can add "
                        "a token to it; chmod o-w it")
    values = [v for value in tokens.values()
              for v in ([value] if isinstance(value, str) else value)]
    if all(isinstance(v, str) and _HASH_PREFIX.match(v) for v in values):
        return problems
    if os.name == "posix" and mode & (stat.S_IRGRP | stat.S_IROTH):
        problems.append(f"{path} holds tokens in clear and is readable by other users; "
                        "chmod 600 it, or store digests (cortex.auth.token_digest)")
    return problems
