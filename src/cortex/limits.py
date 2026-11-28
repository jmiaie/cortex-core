"""Limits on how hard a server can be used: a per-caller rate limiter, and the
settings `cortex serve` takes for it and for its connections.

The limiter is a token bucket (the usual rate-limiting algorithm: a bucket
that refills at a steady rate up to a burst size, one token per request). Two
choices are specific to cortex:

- **A request can cost more than one token, and the bucket can go into debt.**
  A recall is what costs anything, and an MCP batch can hold sixteen of them in
  one POST, so a batch is charged its size. A caller needs one whole token to
  be served; serving it takes the full cost, and the caller is then refused
  until the debt has refilled. A batch is neither refused for ever (it can
  never fit in a burst) nor free.
- **Keys are who is asking.** With authentication that is the principal, which
  cannot be forged. Without it, the client's address: an IPv6 address counts as
  its /64, since one host usually holds a whole /64 and a per-address key would
  be free to rotate. Behind a reverse proxy every client shares the proxy's
  address and so one bucket; use tokens, or limit at the proxy. Forwarding
  headers are never trusted, because anyone can write them.

Nothing here does I/O, logs or counts while holding a lock.
"""
from __future__ import annotations

import ipaddress
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Hashable

# Float rounding makes "advance the clock by exactly the Retry-After" land a
# hair short of a whole token (a monotonic clock is accurate to about a
# nanosecond at the sizes it has). A caller that waited as told is served: the
# tolerance is a microsecond of refill, and a nanotoken.
_EPS = 1e-9
_SLACK_S = 1e-6

DEFAULT_MAX_KEYS = 10_000
# What `cortex serve` uses when nothing says otherwise (the library's own
# default is no cap and no reload: a server built in code behaves as it did).
DEFAULT_MAX_CONNECTIONS = 256
DEFAULT_TOKENS_RELOAD_S = 1.0
MAX_PER_S = 100_000.0
MAX_BURST = 1_000_000
# The longest Retry-After a caller is told, so a tiny rate cannot promise a
# wait of days.
MAX_RETRY_AFTER_S = 3600
# No request is charged more than this, so however large a batch a caller
# writes, the debt it can leave is bounded (the largest MCP batch is 16).
MAX_COST = 64


class RateLimiter:
    """A token bucket per key. `allow(key, cost)` says whether to serve and,
    when not, how long until it would.

    `per_s` is the refill rate and `burst` the bucket size (default: twice the
    rate, at least 5, so a client may make a few recalls together before it is
    held to the rate). Both are validated: a burst under 1 could never serve
    anything.
    """

    def __init__(self, per_s: float, burst: float | None = None, *,
                 clock: Callable[[], float] = time.monotonic,
                 max_keys: int = DEFAULT_MAX_KEYS) -> None:
        if not isinstance(per_s, (int, float)) or isinstance(per_s, bool) \
                or not math.isfinite(per_s) or not 0 < per_s <= MAX_PER_S:
            raise ValueError(f"per_s must be a number above 0 and at most {MAX_PER_S:g}")
        if burst is None:
            burst = max(5.0, math.ceil(2 * per_s))
        if not isinstance(burst, (int, float)) or isinstance(burst, bool) \
                or not math.isfinite(burst) or not 1 <= burst <= MAX_BURST:
            raise ValueError(f"burst must be a number from 1 to {MAX_BURST}")
        if not isinstance(max_keys, int) or isinstance(max_keys, bool) or max_keys < 1:
            raise ValueError("max_keys must be a positive integer")
        self.per_s = float(per_s)
        self.burst = float(burst)
        self.max_keys = max_keys
        self._clock = clock
        self._slack = _EPS + self.per_s * _SLACK_S
        self._lock = threading.Lock()
        # key -> [tokens as of `last`, last]; least recently used first.
        self._buckets: OrderedDict[Hashable, list[float]] = OrderedDict()
        self.evicted_active = 0     # buckets dropped before they had refilled

    def allow(self, key: Hashable, cost: int = 1) -> tuple[bool, float]:
        """(True, 0.0) when `key` may be served now, which takes `cost` tokens
        (and may leave it in debt); else (False, seconds until it may)."""
        cost = max(1, min(int(cost), MAX_COST))
        with self._lock:
            # The clock is read inside the lock: read before it, a thread that
            # stalls writes an older time over a newer one and the gap is
            # refilled twice.
            now = self._clock()
            bucket = self._buckets.get(key)
            if bucket is None:
                self._make_room(now)
                tokens = self.burst
            else:
                tokens = min(self.burst, bucket[0] + max(0.0, now - bucket[1]) * self.per_s)
                self._buckets.move_to_end(key)
            if tokens >= 1 - self._slack:
                self._buckets[key] = [tokens - cost, now]
                return True, 0.0
            self._buckets[key] = [tokens, now]
            return False, min((1 - tokens) / self.per_s, float(MAX_RETRY_AFTER_S))

    def ensure_keys(self, principals: int) -> None:
        """Room for at least twice `principals` keys, so the table never has
        to drop the bucket of a caller that is known and active."""
        self.max_keys = max(self.max_keys, 2 * principals)

    def _make_room(self, now: float) -> None:
        while len(self._buckets) >= self.max_keys:
            _, (tokens, last) = next(iter(self._buckets.items()))
            # A bucket that has refilled is the same as a new one: dropping it
            # loses nothing. Dropping one that has not is a bypass for that
            # caller, which only happens with more active keys than the table
            # holds, and is counted.
            if tokens + max(0.0, now - last) * self.per_s < self.burst - self._slack:
                self.evicted_active += 1
            self._buckets.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._buckets)


def retry_after_header(seconds: float) -> str:
    """The value of a `Retry-After` header for a wait of `seconds`: whole
    seconds, rounded up, at least 1 and at most MAX_RETRY_AFTER_S."""
    return str(max(1, min(MAX_RETRY_AFTER_S, math.ceil(seconds))))


def client_key(address: str) -> str:
    """The key for a client with no principal: its address, with an IPv6
    address reduced to its /64 and an IPv4-mapped one to the IPv4 address.
    Anything that is not an address is cut short and used as it is."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return str(address)[:64]
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network((ip, 64), strict=False))
    return str(ip)


class InFlight:
    """At most `limit` requests running at once per key. A caller with a valid
    token can otherwise hold every connection slot with slow recalls, and the
    rate limit bounds how fast it asks, not how many it has open. Entries are
    removed when they reach zero, so the table holds only callers that have a
    request running."""

    def __init__(self, limit: int) -> None:
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1_000_000:
            raise ValueError("limit must be an integer from 1 to 1000000")
        self.limit = limit
        self._lock = threading.Lock()
        self._running: dict[Hashable, int] = {}

    def acquire(self, key: Hashable) -> bool:
        with self._lock:
            running = self._running.get(key, 0)
            if running >= self.limit:
                return False
            self._running[key] = running + 1
            return True

    def release(self, key: Hashable) -> None:
        with self._lock:
            running = self._running.get(key, 0) - 1
            if running > 0:
                self._running[key] = running
            else:
                self._running.pop(key, None)

    def running(self, key: Hashable) -> int:
        with self._lock:
            return self._running.get(key, 0)


class LogThrottle:
    """At most one log line per key per `interval_s`, carrying the number
    that were skipped, so a flood of refusals is one line and not a million."""

    def __init__(self, interval_s: float = 10.0, *, clock: Callable[[], float] = time.monotonic,
                 max_keys: int = 1024) -> None:
        self.interval_s = interval_s
        self._clock = clock
        self._max_keys = max_keys
        self._lock = threading.Lock()
        self._state: OrderedDict[Hashable, list[float]] = OrderedDict()   # key -> [last, skipped]

    def take(self, key: Hashable = None) -> int | None:
        """None when this line is to be skipped; else how many were skipped
        since the last one that was written."""
        now = self._clock()
        with self._lock:
            entry = self._state.get(key)
            if entry is not None and now - entry[0] < self.interval_s:
                entry[1] += 1
                return None
            skipped = int(entry[1]) if entry is not None else 0
            self._state[key] = [now, 0]
            self._state.move_to_end(key)
            while len(self._state) > self._max_keys:
                self._state.popitem(last=False)
            return skipped


@dataclass(frozen=True)
class CallerLimits:
    """What one principal gets instead of the server's own limits. A field left
    at None is the server's; 0 means no limit for this caller (an operator, say,
    whose own tooling must not be refused). A burst alone needs a rate, the
    caller's or the server's."""
    rate_limit_per_s: float | None = None
    rate_limit_burst: float | None = None
    max_inflight_per_caller: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.rate_limit_per_s, bool):
            raise ValueError("rate_limit_per_s must be a number")
        if self.rate_limit_per_s is not None and self.rate_limit_per_s != 0:
            RateLimiter(self.rate_limit_per_s, self.rate_limit_burst)     # validates both
        b = self.rate_limit_burst
        if b is not None and (not isinstance(b, (int, float)) or isinstance(b, bool)
                              or not math.isfinite(b) or not 1 <= b <= MAX_BURST):
            raise ValueError(f"rate_limit_burst must be a number from 1 to {MAX_BURST}")
        if self.rate_limit_per_s == 0 and self.rate_limit_burst is not None:
            raise ValueError("a burst is meaningless with rate_limit_per_s = 0 (no limit)")
        n = self.max_inflight_per_caller
        if n is not None and (not isinstance(n, int) or isinstance(n, bool)
                              or not 0 <= n <= 1_000_000):
            raise ValueError("max_inflight_per_caller must be an integer from 0 to 1000000")


class RoutedLimiter:
    """The server's rate limiter with per-principal overrides: the same
    `allow` / `ensure_keys` / `__len__` / `evicted_active` as `RateLimiter`.
    A principal with an override has a limiter of its own (or none); every
    other caller shares the default (or none)."""

    def __init__(self, default: "RateLimiter | None",
                 overrides: "dict[str, RateLimiter | None]") -> None:
        self._default = default
        self._overrides = overrides

    def _pick(self, key: Hashable) -> "RateLimiter | None":
        if isinstance(key, tuple) and len(key) == 2 and key[0] == "principal":
            if key[1] in self._overrides:
                return self._overrides[key[1]]
        return self._default

    def allow(self, key: Hashable, cost: int = 1) -> tuple[bool, float]:
        limiter = self._pick(key)
        return (True, 0.0) if limiter is None else limiter.allow(key, cost)

    def ensure_keys(self, principals: int) -> None:
        if self._default is not None:
            self._default.ensure_keys(principals)

    def _all(self) -> "list[RateLimiter]":
        return [x for x in (self._default, *self._overrides.values()) if x is not None]

    def __len__(self) -> int:
        return sum(len(x) for x in self._all())

    @property
    def evicted_active(self) -> int:
        return sum(x.evicted_active for x in self._all())


class RoutedInFlight:
    """`InFlight` with per-principal limits (0: none for that principal)."""

    def __init__(self, default: "InFlight | None", overrides: "dict[str, InFlight | None]") -> None:
        self._default = default
        self._overrides = overrides

    def _pick(self, key: Hashable) -> "InFlight | None":
        if isinstance(key, tuple) and len(key) == 2 and key[0] == "principal" \
                and key[1] in self._overrides:
            return self._overrides[key[1]]
        return self._default

    def acquire(self, key: Hashable) -> bool:
        gate = self._pick(key)
        return True if gate is None else gate.acquire(key)

    def release(self, key: Hashable) -> None:
        gate = self._pick(key)
        if gate is not None:
            gate.release(key)

    def running(self, key: Hashable) -> int:
        gate = self._pick(key)
        return 0 if gate is None else gate.running(key)


@dataclass(frozen=True)
class ServerLimits:
    """What `cortex serve` is told about limits. The library default is none
    (a `CortexServer` made without this behaves as it always has); the
    command line and the config file default `max_connections` to 256.

    `max_connections`: open connections the server holds at once; 0 means no
    cap. `rate_limit_per_s`: recalls per second per caller; None means no
    limit. `rate_limit_burst`: the bucket size (see `RateLimiter`).
    `max_inflight_per_caller`: recalls one caller may have running at once;
    0 means no limit."""
    max_connections: int = 0
    rate_limit_per_s: float | None = None
    rate_limit_burst: float | None = None
    max_inflight_per_caller: int = 0
    callers: dict = field(default_factory=dict)     # principal -> CallerLimits

    def __post_init__(self) -> None:
        if not isinstance(self.max_connections, int) or isinstance(self.max_connections, bool) \
                or not 0 <= self.max_connections <= 1_000_000:
            raise ValueError("max_connections must be an integer from 0 to 1000000 (0: no cap)")
        if not isinstance(self.max_inflight_per_caller, int) \
                or isinstance(self.max_inflight_per_caller, bool) \
                or not 0 <= self.max_inflight_per_caller <= 1_000_000:
            raise ValueError("max_inflight_per_caller must be an integer from 0 to 1000000 "
                             "(0: no limit)")
        for principal, own in self.callers.items():
            if not isinstance(principal, str) or not isinstance(own, CallerLimits):
                raise ValueError("callers must map a principal name to CallerLimits")
        object.__setattr__(self, "callers", dict(self.callers))     # a copy: not aliased
        if self.rate_limit_burst is not None and self.rate_limit_per_s is None:
            raise ValueError("rate_limit_burst needs rate_limit_per_s")
        if self.rate_limit_per_s is not None:
            RateLimiter(self.rate_limit_per_s, self.rate_limit_burst)    # validates both

    def inflight(self) -> "RoutedInFlight | InFlight | None":
        default = InFlight(self.max_inflight_per_caller) if self.max_inflight_per_caller else None
        overrides: dict[str, InFlight | None] = {}
        for principal, own in self.callers.items():
            if own.max_inflight_per_caller is not None:
                overrides[principal] = (InFlight(own.max_inflight_per_caller)
                                        if own.max_inflight_per_caller else None)
        if not overrides:
            return default
        return RoutedInFlight(default, overrides)

    def limiter(self, principals: int = 0) -> "RoutedLimiter | RateLimiter | None":
        default = (RateLimiter(self.rate_limit_per_s, self.rate_limit_burst)
                   if self.rate_limit_per_s is not None else None)
        overrides: dict[str, RateLimiter | None] = {}
        for principal, own in self.callers.items():
            if own.rate_limit_per_s is None and own.rate_limit_burst is None:
                continue
            per_s = self.rate_limit_per_s if own.rate_limit_per_s is None else own.rate_limit_per_s
            if per_s == 0:
                overrides[principal] = None                  # no limit for this caller
                continue
            if per_s is None:
                raise ValueError(f"[server.callers.{principal}] rate_limit_burst needs a rate")
            overrides[principal] = RateLimiter(per_s, own.rate_limit_burst)
        if default is not None:
            default.ensure_keys(principals)
        if not overrides:
            return default
        return RoutedLimiter(default, overrides)
