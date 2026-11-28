"""A deployment, described in one TOML file.

`cortex serve --config cortex.toml` and `cortex mcp --config cortex.toml` run
what the file describes: which brains, how they are trusted, how the gate is
set, per-tenant overrides, where the bearer tokens live, where telemetry goes.
`cortex check --config cortex.toml` loads it and prints what it found without
serving. See `examples/cortex.toml` for every key with its default.

Rules the loader enforces, because a configuration that is quietly wrong is
worse than one that refuses to start:

- An unknown table or key is an error, with the nearest valid name suggested.
  A misspelt `tau_low` that was ignored would change which queries cost extra
  calls and nothing would say so.
- A value of the wrong type, or out of range, is an error that names the key
  as `[table] key`. Nothing is coerced: `port = "8765"` is refused.
- Secrets do not belong here. Bearer tokens stay in their own file
  (`[server] tokens_file`, see `cortex.auth`), which is only ever read for its
  digests of them; no key of this file takes a token or a password. A brain
  that needs one (`kind = "mcp"`) names the environment variable that holds it
  (`token_env`, `env_pass`), and an `env` key that looks like a secret is refused.
- Relative paths are relative to the directory of the config file, not to the
  working directory, so the same file works wherever it is launched from.
- Brains are created while loading. A brain that cannot be created (an engine
  that is not installed, a path that does not exist) fails the load, naming
  the brain, instead of serving without it.

The file is trusted input. `kind = "python"` imports and runs the class it
names, so anyone who can write the file can run code as the server. A file
that other users can write to is warned about.

What it does not cover: a learned gate, a fitted calibrator, a persistent
bandit, a resolver function for tenants, or a custom authorizer. Those are
objects, not settings; build the `Router` in Python for them.
"""
from __future__ import annotations

import difflib
import importlib
import math
import os
import re
import stat
import sys
import tomllib
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .auth import MAX_RELOAD_S, MIN_RELOAD_S, TokenAuth
from .limits import (DEFAULT_MAX_CONNECTIONS, DEFAULT_TOKENS_RELOAD_S, MAX_BURST, MAX_PER_S,
                     CallerLimits, ServerLimits)
from .authz import principal_allowlist
from .cache import TTLCache
from .classify.intent import INTENTS
from .prometheus import PrometheusTelemetry
from .router.config import GateConfig
from .router.gate import Gate
from .router.router import Router
from .telemetry import FanoutTelemetry, JsonLinesTelemetry, SqliteTelemetry
from .tenants import TenantConfig
from .trust import DEFAULT_POLICY, Trust, TrustPolicy, TrustRule
from .validation import MAX_PRINCIPAL_CHARS, valid_principal

__all__ = ["ConfigError", "Deployment", "Plan", "load", "parse", "problems", "summarize"]

MAX_NAME_LENGTH = 64
MAX_FILE_BYTES = 1 << 20
# Bounds that keep a value inside what the standard library will accept (a
# threading timeout above ~9e9 s raises, and fails brains at recall time).
MAX_TIMEOUT_S = 86_400.0
MAX_WORKERS = 1024
MAX_CACHE_SIZE = 1_000_000
_CLASS_REF = re.compile(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*")
_BRAIN_KINDS = ("locus", "ompa", "mcp", "demo-locus", "demo-ompa", "demo-kg", "python")
# An `env` value in a config file is read by anyone who can read the file. A
# variable named like a secret belongs in `env_pass`, which copies it from
# cortex's own environment at start-up.
_SECRET_NAME = re.compile(
    r"(?i)(token|secret|passw|pwd|passphrase|credential|auth|private|cookie|signing|dsn"
    r"|api_?key|access_?key|(^|[_\-.])key($|[_\-.])|_url$|connection_?string)")
_TIERS = tuple(t.value for t in Trust)


class ConfigError(ValueError):
    """The configuration cannot be used. The message says which key."""


@dataclass
class Deployment:
    """What a config file describes, built and ready to run."""
    router: Router
    source: Path
    auth: TokenAuth | None = None
    metrics: PrometheusTelemetry | None = None   # also served at /metrics
    host: str = "127.0.0.1"
    port: int = 8765
    streaming: bool = False                      # serve POST /recall/stream
    mcp: bool = True                             # serve POST /mcp
    allowed_origins: tuple[str, ...] = ()
    allowed_hosts: tuple[str, ...] = ()
    tokens_file: Path | None = None
    mcp_principal: str | None = None             # for `cortex mcp`
    mcp_workers: int = 8
    allow_force_modes: tuple[str, ...] | None = None
    brain_kinds: dict[str, str] = field(default_factory=dict)
    sinks: list[str] = field(default_factory=list)
    _sinks: list = field(default_factory=list, repr=False)
    # Appended after the fields above so that positional construction keeps its meaning.
    tokens_reload_s: float | None = DEFAULT_TOKENS_RELOAD_S    # None: read the file once
    tokens_max_stale_s: float | None = None                    # None: never fail closed
    limits: ServerLimits = field(default_factory=lambda: ServerLimits(
        max_connections=DEFAULT_MAX_CONNECTIONS))
    mcp_progress: bool = True                                  # send notifications/progress

    def close(self) -> None:
        """Stop the router, end what the brains started (a server that
        `kind = "mcp"` launched), and close the telemetry sinks."""
        self.router.close()
        for brain in self.router.brains.values():
            _close(brain)
        for sink in self._sinks:
            _close(sink)
        _close(self.auth)               # stops the thread that follows a tokens file


def _close(obj: object) -> None:
    close = getattr(obj, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


@dataclass
class Plan:
    """A configuration that has been read and validated in full, and in which
    nothing has been created: no brain, store, telemetry file or token read.
    `build` creates what it describes. The command line decides whether to
    serve (the address, whether auth is on) from a plan, before building."""
    source: Path
    host: str = "127.0.0.1"
    port: int = 8765
    streaming: bool = False
    mcp: bool = True
    allowed_origins: tuple[str, ...] = ()
    allowed_hosts: tuple[str, ...] = ()
    tokens_file: Path | None = None
    mcp_principal: str | None = None
    mcp_workers: int = 8
    allow_force_modes: tuple[str, ...] | None = None
    jsonl: Path | None = None
    sqlite: Path | None = None
    metrics: bool = False
    specs: dict = field(default_factory=dict, repr=False)
    gate_config: GateConfig = field(default_factory=GateConfig, repr=False)
    policy: TrustPolicy | None = field(default=None, repr=False)
    router_kwargs: dict = field(default_factory=dict, repr=False)
    strict_tenants: bool = False
    tenants: dict = field(default_factory=dict, repr=False)
    tokens_reload_s: float | None = DEFAULT_TOKENS_RELOAD_S
    limits: ServerLimits = field(default_factory=lambda: ServerLimits(
        max_connections=DEFAULT_MAX_CONNECTIONS))
    tokens_max_stale_s: float | None = None
    mcp_progress: bool = True

    def load_auth(self, tokens_file: str | os.PathLike | None = None) -> TokenAuth | None:
        """The tokens in `tokens_file`, or else in the config's own; None when
        neither is set. Raises `ConfigError`."""
        path = Path(tokens_file).expanduser() if tokens_file is not None else self.tokens_file
        if path is None:
            return None
        try:
            return TokenAuth.from_file(path)
        except (OSError, ValueError) as e:
            raise ConfigError(f"tokens file {path}: {e}") from None

    def build(self, auth: TokenAuth | None = None, *, telemetry: bool = True) -> Deployment:
        """Create the brains, the telemetry sinks and the router. With
        `telemetry=False` nothing is recorded anywhere (what `cortex check`
        wants: a smoke test must not write into the data used to tune the
        gate). Whatever was created is closed again if something fails."""
        brains: dict[str, Any] = {}
        sinks: list = []
        labels: list[str] = []
        try:
            for name, spec in self.specs.items():
                brains[name] = spec.create()
            if telemetry:
                try:
                    if self.jsonl is not None:
                        sinks.append(JsonLinesTelemetry(self.jsonl))
                        labels.append(f"jsonl:{self.jsonl}")
                    if self.sqlite is not None:
                        sinks.append(SqliteTelemetry(self.sqlite))
                        labels.append(f"sqlite:{self.sqlite}")
                except Exception as e:
                    raise ConfigError(f"[telemetry]: cannot open its file: "
                                      f"{type(e).__name__}: {e}") from None
            metrics = PrometheusTelemetry() if telemetry and self.metrics else None
            if metrics is not None:
                sinks.append(metrics)
                labels.append("prometheus")
            sink = sinks[0] if len(sinks) == 1 else FanoutTelemetry(*sinks) if sinks else None
            competence = {name: dict(b.competence) for name, b in brains.items()}
            try:
                router = Router(brains, gate=Gate(self.gate_config, competence), telemetry=sink,
                                trust_policy=self.policy, tenants=self.tenants or None,
                                strict_tenants=self.strict_tenants, **self.router_kwargs)
            except (TypeError, ValueError) as e:
                raise ConfigError(f"the router could not be built: {e}") from None
        except BaseException:
            for obj in (*brains.values(), *sinks):
                _close(obj)
            raise
        return Deployment(
            router=router, source=self.source, auth=auth, metrics=metrics, host=self.host,
            port=self.port, streaming=self.streaming, mcp=self.mcp,
            allowed_origins=self.allowed_origins, allowed_hosts=self.allowed_hosts,
            tokens_file=self.tokens_file, mcp_principal=self.mcp_principal,
            mcp_workers=self.mcp_workers, allow_force_modes=self.allow_force_modes,
            brain_kinds={n: s.kind for n, s in self.specs.items()}, sinks=labels, _sinks=sinks,
            tokens_reload_s=self.tokens_reload_s, limits=self.limits,
            tokens_max_stale_s=self.tokens_max_stale_s, mcp_progress=self.mcp_progress)



# ── reading a table ──────────────────────────────────────────────────────


def _show(value: object) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


class _Table:
    """One TOML table being read. Every key the loader asks for is marked
    used; `done()` refuses whatever is left."""

    def __init__(self, data: object, where: str):
        if not isinstance(data, dict):
            raise ConfigError(f"{where} must be a table, not {_show(data)}")
        self.data, self.where = data, where
        self._used: set[str] = set()

    def has(self, key: str) -> bool:
        return key in self.data

    def raw(self, key: str) -> Any:
        self._used.add(key)
        return self.data.get(key)

    def _bad(self, key: str, expected: str) -> ConfigError:
        return ConfigError(f"{self.where} {key}: must be {expected}, "
                           f"not {_show(self.data[key])}")

    def string(self, key: str, default: str | None = None, *, nonempty: bool = True,
               choices: tuple[str, ...] | None = None) -> str | None:
        self._used.add(key)
        if key not in self.data:
            return default
        value = self.data[key]
        if (not isinstance(value, str) or (nonempty and not value.strip())
                or not value.isprintable()):
            raise self._bad(key, "a non-empty string" if nonempty else "a string")
        if choices is not None and value not in choices:
            raise self._bad(key, "one of " + ", ".join(choices))
        return value

    def boolean(self, key: str, default: bool | None = None) -> bool | None:
        self._used.add(key)
        if key not in self.data:
            return default
        if not isinstance(self.data[key], bool):
            raise self._bad(key, "true or false")
        return self.data[key]

    def integer(self, key: str, default: int | None = None, *, low: int, high: int | None = None
                ) -> int | None:
        self._used.add(key)
        if key not in self.data:
            return default
        value = self.data[key]
        if (not isinstance(value, int) or isinstance(value, bool) or value < low
                or (high is not None and value > high)):
            raise self._bad(key, f"an integer from {low}" + (f" to {high}" if high is not None else " up"))
        return value

    def number(self, key: str, default: float | None = None, *, low: float,
               high: float | None = None, exclusive_low: bool = False) -> float | None:
        self._used.add(key)
        if key not in self.data:
            return default
        value = self.data[key]
        if isinstance(value, int) and not isinstance(value, bool):
            try:
                value = float(value)
            except OverflowError:    # an integer too large for a float is not in any range
                raise self._bad(key, "a number in range") from None
        ok = (isinstance(value, (int, float)) and not isinstance(value, bool)
              and math.isfinite(value)
              and (value > low if exclusive_low else value >= low)
              and (high is None or value <= high))
        if not ok:
            bound = f"greater than {low}" if exclusive_low else f"at least {low}"
            raise self._bad(key, f"a number {bound}" + (f" and at most {high:g}" if high is not None else ""))
        return float(value)

    def strings(self, key: str, default: list[str] | None = None) -> list[str] | None:
        self._used.add(key)
        if key not in self.data:
            return default
        value = self.data[key]
        if not isinstance(value, list) or not all(
                isinstance(v, str) and v.strip() and v.isprintable() for v in value):
            raise self._bad(key, "a list of non-empty strings")
        return list(value)

    def table(self, key: str) -> "_Table | None":
        self._used.add(key)
        if key not in self.data:
            return None
        return _Table(self.data[key], f"[{_dotted(self.where, key)}]")

    def done(self) -> None:
        unknown = [k for k in self.data if k not in self._used]
        if not unknown:
            return
        key = unknown[0]
        close = difflib.get_close_matches(key, sorted(self._used), n=1)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        raise ConfigError(f"{self.where or 'the file'} has no key or table {_show(key)}{hint}")


def _dotted(where: str, key: str) -> str:
    """`[a.b]` + `c` -> `a.b.c`; the top level has no name."""
    base = where.strip("[]")
    return f"{base}.{key}" if base else key


def _path(table: _Table, key: str, base: Path) -> Path | None:
    value = table.string(key)
    if value is None:
        return None
    return _resolve(value, base, f"{table.where} {key}")


def _resolve(value: str, base: Path, where: str) -> Path:
    if "\0" in value:
        raise ConfigError(f"{where}: a path cannot contain a NUL character")
    try:
        path = Path(value).expanduser()
    except RuntimeError:
        raise ConfigError(f"{where}: cannot work out the home directory in {_show(value)}") from None
    return path if path.is_absolute() else base / path


# ── loading ──────────────────────────────────────────────────────────────


def load(path: str | os.PathLike) -> Deployment:
    """Read, validate and build, with the tokens file the config names.
    Raises `ConfigError`; whatever was created before a failure is closed."""
    plan = parse(path)
    return plan.build(auth=plan.load_auth())


def parse(path: str | os.PathLike) -> Plan:
    """Read and validate the file, creating nothing. Raises `ConfigError`."""
    source = Path(os.path.abspath(Path(path).expanduser()))   # not resolve(): the file's own directory
    data = _read(source)
    _warn_if_writable(source)
    try:
        return _plan(data, source)
    except ConfigError as e:
        raise ConfigError(f"{source}: {e}") from None


def _read(source: Path) -> dict:
    try:
        # A special file (a device, a FIFO) has no size to check and can block
        # or never end, so only a regular file is read, and at most MAX bytes.
        if not stat.S_ISREG(os.stat(source).st_mode):
            raise ConfigError(f"{source}: not a regular file")
        with open(source, "rb") as f:
            raw = f.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            raise ConfigError(f"{source}: larger than {MAX_FILE_BYTES} bytes")
        if raw.startswith((b"\xff\xfe", b"\xfe\xff", b"\xef\xbb\xbf")):
            raise ConfigError(f"{source}: must be UTF-8 without a byte order mark")
        return tomllib.loads(raw.decode("utf-8"))
    except ConfigError:
        raise
    except FileNotFoundError:
        raise ConfigError(f"{source}: no such file") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{source}: not valid TOML: {e}") from None
    except UnicodeDecodeError:
        raise ConfigError(f"{source}: must be UTF-8 text") from None
    except (RecursionError, MemoryError):
        raise ConfigError(f"{source}: too deeply nested or too large to read") from None
    except (OSError, ValueError) as e:
        raise ConfigError(f"{source}: cannot be read: {type(e).__name__}") from None


def _warn_if_writable(path: Path) -> None:
    try:
        mode = path.stat().st_mode
    except OSError:
        return
    if os.name == "posix" and mode & stat.S_IWOTH:
        warnings.warn(f"{path} is writable by every user, and a config can name code "
                      "to run (kind = \"python\"); chmod o-w it", RuntimeWarning, stacklevel=4)


def _telemetry_path(table: _Table, key: str, base: Path, others: set[Path]) -> Path | None:
    """A telemetry file, checked without touching the disk: it must not be
    one of the other files this configuration uses (appending events to the
    config or the tokens file corrupts it), nor a directory, and the
    directory it goes in must be one that can be written to."""
    path = _path(table, key, base)
    if path is None:
        return None
    path = Path(os.path.abspath(path))
    where = f"{table.where} {key}"
    if path in others:
        raise ConfigError(f"{where}: {path} is already used by this configuration for "
                          "something else")
    if path.is_dir():
        raise ConfigError(f"{where}: {path} is a directory, not a file")
    if path.exists() and not path.is_file():
        raise ConfigError(f"{where}: {path} is not a regular file")
    ancestor = path.parent
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
        raise ConfigError(f"{where}: cannot create {path}: {ancestor} is not a writable directory")
    return path


def _plan(data: dict, source: Path) -> Plan:
    """Everything is validated here and nothing is created: a configuration
    that is wrong must not leave engine stores or telemetry files behind."""
    base = source.parent
    top = _Table(data, "")
    server = top.table("server")
    mcp_table = top.table("mcp")
    router_table = top.table("router")
    gate_table = top.table("gate")
    trust_table = top.table("trust")
    brains_table = top.table("brains")
    tenants_table = top.table("tenants")
    telemetry_table = top.table("telemetry")
    top.done()

    plan = Plan(source=source)
    if server is not None:
        plan.host = _check_host(server.string("host", plan.host), "[server] host")
        plan.port = server.integer("port", plan.port, low=0, high=65535)
        plan.streaming = server.boolean("streaming", plan.streaming)
        plan.mcp = server.boolean("mcp", plan.mcp)
        plan.allowed_origins = tuple(server.strings("allowed_origins", []))
        for origin in plan.allowed_origins:
            # An origin is compared exactly: no wildcard, no path, no slash.
            if not re.fullmatch(r"https?://[^\s/]+", origin):
                raise ConfigError(f"[server] allowed_origins: {_show(origin)} is not an origin: "
                                  'write scheme://host[:port], e.g. "https://app.example.com" '
                                  "(no path, no trailing slash, no wildcard)")
        plan.allowed_hosts = tuple(server.strings("allowed_hosts", []))
        plan.tokens_file = _path(server, "tokens_file", base)
        # 0 turns following the tokens file off (the default is on, so it needs a way to).
        reload_s = server.number("tokens_reload_s", DEFAULT_TOKENS_RELOAD_S, low=0,
                                 high=MAX_RELOAD_S)
        if 0 < reload_s < MIN_RELOAD_S:
            raise ConfigError(f"[server] tokens_reload_s: expected 0 (read the file once) or at "
                              f"least {MIN_RELOAD_S:g} seconds (each check reads the file)")
        plan.tokens_reload_s = reload_s or None
        stale = server.number("tokens_max_stale_s", 0, low=0, high=7 * 86400)
        if stale:
            if plan.tokens_reload_s is None:
                raise ConfigError("[server] tokens_max_stale_s needs the tokens file to be "
                                  "followed (tokens_reload_s above 0)")
            if stale < plan.tokens_reload_s:
                raise ConfigError("[server] tokens_max_stale_s: expected at least tokens_reload_s")
            plan.tokens_max_stale_s = stale
        connections = server.integer("max_connections", DEFAULT_MAX_CONNECTIONS, low=0,
                                     high=1_000_000)
        per_s = server.number("rate_limit_per_s", None, low=0, high=MAX_PER_S,
                              exclusive_low=True)
        burst = server.number("rate_limit_burst", None, low=1, high=MAX_BURST)
        inflight = server.integer("max_inflight_per_caller", 0, low=0, high=1_000_000)
        if burst is not None and per_s is None:
            raise ConfigError("[server] rate_limit_burst needs rate_limit_per_s")
        callers: dict[str, CallerLimits] = {}
        callers_table = server.table("callers")
        if callers_table is not None:
            for principal in list(callers_table.data):
                _check_principal(principal, "[server.callers]")
                own = callers_table.table(principal)
                if own is None or not isinstance(callers_table.data[principal], dict):
                    raise ConfigError(f"[server.callers.{principal}] must be a table")
                try:
                    callers[principal] = CallerLimits(
                        rate_limit_per_s=own.number("rate_limit_per_s", None, low=0,
                                                    high=MAX_PER_S),
                        rate_limit_burst=own.number("rate_limit_burst", None, low=1,
                                                    high=MAX_BURST),
                        max_inflight_per_caller=own.integer("max_inflight_per_caller", None,
                                                            low=0, high=1_000_000))
                except ValueError as e:
                    raise ConfigError(f"[server.callers.{principal}]: {e}") from None
                own.done()
            callers_table.done()
        try:
            plan.limits = ServerLimits(max_connections=connections, rate_limit_per_s=per_s,
                                       rate_limit_burst=burst, max_inflight_per_caller=inflight,
                                       callers=callers)
            plan.limits.limiter()                      # a burst with no rate anywhere is an error
        except ValueError as e:
            raise ConfigError(f"[server]: {e}") from None
        server.done()

    if mcp_table is not None:
        plan.mcp_principal = mcp_table.string("principal")
        if plan.mcp_principal is not None:
            _check_principal(plan.mcp_principal, "[mcp] principal")
        plan.mcp_workers = mcp_table.integer("workers", plan.mcp_workers, low=1, high=64)
        plan.mcp_progress = mcp_table.boolean("progress", plan.mcp_progress)
        mcp_table.done()

    # Brains are described first, because the gate and tenants name them, but
    # created last.
    if brains_table is None or not brains_table.data:
        raise ConfigError("[brains] needs at least one brain, e.g. [brains.notes] with "
                          'kind = "locus"; see examples/cortex.toml')
    for name in brains_table.data:
        _check_name(name, "[brains]")
        plan.specs[name] = _brain_spec(name, brains_table.table(name), base)
    brains_table.done()
    names = set(plan.specs)

    plan.gate_config = _gate_config(gate_table, GateConfig(), names)
    plan.policy = _trust_policy(trust_table)

    if router_table is not None:
        kwargs = plan.router_kwargs
        kwargs["timeout_s"] = router_table.number("timeout_s", 5.0, low=0, high=MAX_TIMEOUT_S,
                                                  exclusive_low=True)
        workers = router_table.integer("max_workers", None, low=1, high=MAX_WORKERS)
        if workers is not None:
            kwargs["max_workers"] = workers
        kwargs["sanitize_output"] = router_table.boolean("sanitize_output", False)
        kwargs["log_queries"] = router_table.boolean("log_queries", False)
        plan.strict_tenants = router_table.boolean("strict_tenants", False)
        allowed = router_table.strings("allow_force_modes")
        if allowed is not None:
            for principal in allowed:
                _check_principal(principal, "[router] allow_force_modes")
            kwargs["authorizer"] = principal_allowlist(set(allowed))
            plan.allow_force_modes = tuple(allowed)
        ttl = router_table.number("cache_ttl_s", None, low=0, high=MAX_TIMEOUT_S,
                                  exclusive_low=True)
        size = router_table.integer("cache_max_size", None, low=1, high=MAX_CACHE_SIZE)
        if size is not None and ttl is None:
            raise ConfigError("[router] cache_max_size needs cache_ttl_s")
        if ttl is not None:
            kwargs["cache"] = TTLCache(ttl_s=ttl, max_size=size or 1000)
        router_table.done()

    if tenants_table is not None:
        for principal in tenants_table.data:
            _check_principal(principal, "[tenants]")
            plan.tenants[principal] = _tenant(tenants_table.table(principal),
                                              plan.gate_config, names)
        tenants_table.done()
    if plan.strict_tenants and not plan.tenants:
        raise ConfigError("[router] strict_tenants = true needs at least one "
                          "[tenants.<principal>]: with none, every recall would be refused")

    if telemetry_table is not None:
        taken = {source} | ({Path(os.path.abspath(plan.tokens_file))} if plan.tokens_file else set())
        plan.jsonl = _telemetry_path(telemetry_table, "jsonl", base, taken)
        plan.sqlite = _telemetry_path(telemetry_table, "sqlite", base,
                                      taken | ({plan.jsonl} if plan.jsonl else set()))
        plan.metrics = telemetry_table.boolean("metrics", False)
        telemetry_table.done()
    return plan


def _check_host(host: str, where: str) -> str:
    if any(c.isspace() or not c.isprintable() for c in host) or len(host) > 255:
        raise ConfigError(f"{where}: {_show(host)} is not a host name or address")
    return host



# ── names ────────────────────────────────────────────────────────────────


def _check_name(name: str, where: str) -> None:
    if (not name or name != name.strip() or len(name) > MAX_NAME_LENGTH
            or any(c.isspace() or not c.isprintable() for c in name)):
        raise ConfigError(f"{where}: {_show(name)} is not a usable name: use 1 to "
                          f"{MAX_NAME_LENGTH} printable characters with no whitespace")


def _check_principal(principal: str, where: str) -> None:
    if not valid_principal(principal):
        raise ConfigError(f"{where}: {_show(principal)} is not a principal name: 1 to "
                          f"{MAX_PRINCIPAL_CHARS} printable characters with no whitespace")


# ── brains ───────────────────────────────────────────────────────────────


@dataclass
class _BrainSpec:
    """A validated description of a brain: nothing has been created."""
    name: str
    kind: str
    where: str
    build: Callable[[], Any]
    trust: str | None
    lineage: str | None
    competence: dict[str, float]
    secrets: tuple[str, ...] = ()   # values given to a user class, kept out of error text
    match_strength: str | None = None   # "lexical" | "none"; None: what the brain declares

    def create(self):
        from .adapters.base import Brain
        brain = None
        try:
            brain = self.build()
            if not isinstance(brain, Brain):
                raise ConfigError(f"{self.where}: {type(brain).__name__} is not a cortex Brain")
            brain.name = self.name
            if self.trust is not None:
                brain.trust = Trust(self.trust)
            if self.lineage is not None:
                brain.lineage = self.lineage
            if self.match_strength is not None:
                brain.match_strength = "" if self.match_strength == "none" else self.match_strength
            # A new dict on the instance: a class that never called
            # Brain.__init__ would otherwise have its class-level dict, shared
            # by every instance, written to.
            brain.competence = {**brain.competence, **self.competence}
            return brain
        except BaseException as e:
            _close(brain)         # whatever was made before this failed is not leaked
            if isinstance(e, ConfigError):
                raise
            if isinstance(e, ImportError):
                raise ConfigError(f"{self.where}: kind {self.kind!r} needs a package that is "
                                  f"not installed: {self._redact(e)}") from None
            if isinstance(e, Exception):
                raise ConfigError(f"{self.where}: could not be created: "
                                  f"{type(e).__name__}: {self._redact(e)}") from None
            raise

    def _redact(self, error: Exception) -> str:
        """The error's text without any value the config gave to a user
        class: its arguments are the class's own and may be credentials."""
        text = str(error)
        for secret in self.secrets:
            text = text.replace(secret, "***")
        return text


def _string_values(value: object) -> list[str]:
    if isinstance(value, str):
        return [value] if len(value) >= 4 else []
    if isinstance(value, dict):
        return [s for v in value.values() for s in _string_values(v)]
    if isinstance(value, list):
        return [s for v in value for s in _string_values(v)]
    return []


def _existing_dir(path: Path, where: str, what: str, create: bool) -> None:
    """A path to something that already exists (an indexed store, a vault),
    unless the file says to create it: a typo must not quietly make an empty
    one that answers nothing."""
    if not create and not path.is_dir():
        raise ConfigError(f"{where}: {what} {path} does not exist. A mistyped path would "
                          "create an empty one that never matches anything; point it at "
                          "an existing one, or set create = true to start an empty one")


def _brain_spec(name: str, table: _Table, base: Path) -> _BrainSpec:
    where = table.where
    kind = table.string("kind", choices=_BRAIN_KINDS)
    if kind is None:
        raise ConfigError(f"{where} needs kind = one of " + ", ".join(_BRAIN_KINDS))
    trust = table.string("trust", choices=_TIERS)
    lineage = table.string("lineage", nonempty=False)
    match_strength = table.string("match_strength", choices=("lexical", "none"))
    competence_table = table.table("competence")
    competence: dict[str, float] = {}
    if competence_table is not None:
        for intent in competence_table.data:
            if intent not in INTENTS:
                close = difflib.get_close_matches(intent, INTENTS, n=1)
                hint = f" (did you mean {close[0]!r}?)" if close else ""
                raise ConfigError(f"{competence_table.where} has no intent {_show(intent)}{hint}; "
                                  "the intents are " + ", ".join(INTENTS))
            competence[intent] = competence_table.number(intent, low=0.0, high=1.0)
        competence_table.done()
    secrets: tuple[str, ...] = ()

    if kind == "locus":
        from .adapters.locus_engine import LocusEngineBrain
        options: dict[str, Any] = {}
        store = _path(table, "store_path", base) or base / ".locus"
        create = table.boolean("create", False)
        _existing_dir(store, where, "the Locus store", create)
        options["store_path"] = str(store)
        for key in ("use_links", "use_cache"):
            value = table.boolean(key)
            if value is not None:
                options[key] = value
        root = _path(table, "origin_root", base)
        if root is not None:
            options["origin_root"] = str(root)
        mode = table.string("mode", choices=("bm25", "hybrid"))
        if mode is not None:
            options["mode"] = mode
        options["origin_prefix"] = table.string("origin_prefix", "", nonempty=False)
        table.done()

        def build():
            return LocusEngineBrain(**options)
    elif kind == "ompa":
        from .adapters.ompa_engine import OmpaEngineBrain
        vault = _path(table, "vault_path", base)
        if vault is None:
            raise ConfigError(f"{where} needs vault_path")
        create = table.boolean("create", False)
        _existing_dir(vault, where, "the OMPA vault", create)
        options = {"hybrid": table.boolean("hybrid", True),
                   "origin_prefix": table.string("origin_prefix", "", nonempty=False)}
        for key in ("wing", "room"):
            value = table.string(key)
            if value is not None:
                options[key] = value
        vaults = table.strings("vaults")
        if vaults is not None:
            resolved = [_resolve(v, base, f"{where} vaults") for v in vaults]
            for extra in resolved:
                _existing_dir(extra, where, "the OMPA vault", create)
            options["vaults"] = [str(p) for p in resolved]
        table.done()

        def build():
            return OmpaEngineBrain(str(vault), **options)
    elif kind == "mcp":
        build = _mcp_build(where, table, base)
    elif kind == "python":
        ref = table.string("class")
        if ref is None or not _CLASS_REF.fullmatch(ref):
            raise ConfigError(f'{where} needs class = "package.module:ClassName"')
        args = table.raw("args")
        if args is not None and not isinstance(args, dict):
            raise ConfigError(f"{where} args: must be a table of the class's arguments")
        secrets = tuple(_string_values(args or {}))
        table.done()

        def build():
            return _instantiate(where, ref, dict(args or {}), base)
    else:
        from .adapters import KgBrain, LocusBrain, OmpaBrain
        cls = {"demo-locus": LocusBrain, "demo-ompa": OmpaBrain, "demo-kg": KgBrain}[kind]
        table.done()

        def build():
            return cls()
    return _BrainSpec(name, kind, where, build, trust, lineage, competence, secrets,
                      match_strength=match_strength)


def _mcp_build(where: str, table: _Table, base: Path) -> Callable[[], Any]:
    """Validate a `kind = "mcp"` brain and return what creates it. Nothing is
    started or reached here: a missing program or unset variable is an error
    now, a server that will not answer is for the first query to find out."""
    import shutil
    from .adapters.mcp_brain import McpBrain, check_options
    command = table.strings("command")
    url = table.string("url")
    if (command is None) == (url is None):
        raise ConfigError(f"{where} needs exactly one of command = [...] (start a server) "
                          "and url = \"...\" (reach one)")
    tool = table.string("tool")
    if tool is None:
        raise ConfigError(f"{where} needs tool = the name of the server's search tool")
    options: dict[str, Any] = {"tool": tool}
    for key, default in (("query_arg", "query"),):
        options[key] = table.string(key, default)
    options["limit_arg"] = table.string("limit_arg")
    for key in ("results_path", "text_field", "origin_field", "score_field", "id_field"):
        value = table.string(key)
        if value is not None:
            options[key] = value
    prefix = table.string("origin_prefix", nonempty=False)
    if prefix is not None:
        if not prefix.strip("/ "):
            raise ConfigError(f"{where} origin_prefix: must not be empty. The prefix keeps the "
                              "remote's names from matching your own trust rules (notes/*, "
                              "people/*); leave it out for the default \"<name>/\", or give a "
                              "trust rule for the prefix you choose")
        options["origin_prefix"] = prefix
    arguments = table.raw("arguments")
    if arguments is not None and not isinstance(arguments, dict):
        raise ConfigError(f"{where} arguments: must be a table of the tool's other arguments")
    options["arguments"] = arguments or {}
    options["protocol"] = table.string("protocol", "handshake")
    options["timeout_s"] = table.number("timeout_s", 5.0, low=0.0, high=MAX_TIMEOUT_S,
                                        exclusive_low=True)
    options["connect_timeout_s"] = table.number("connect_timeout_s", 30.0, low=0.0,
                                                high=MAX_TIMEOUT_S, exclusive_low=True)
    options["max_response_bytes"] = table.integer("max_response_bytes", 2 << 20, low=1,
                                                  high=64 << 20)
    options["allow_writes"] = table.boolean("allow_writes", False)
    options["check_tool"] = table.boolean("check_tool", True)
    options["failure_threshold"] = table.integer("failure_threshold", 3, low=1, high=1000)
    options["cooldown_s"] = table.number("cooldown_s", 30.0, low=0.0, high=MAX_TIMEOUT_S)

    env_table = table.table("env")
    env: dict[str, str] = {}
    if env_table is not None:
        for key in env_table.data:
            if _SECRET_NAME.search(str(key)):
                raise ConfigError(f"{env_table.where}: {key} looks like a secret, and a config "
                                  "file must not hold one. Put its name in env_pass = [...] "
                                  "instead, and set it in cortex's own environment")
            value = env_table.string(str(key), nonempty=False)
            if value is not None and ("\0" in value or len(value) > 4096):
                raise ConfigError(f"{env_table.where} {key}: not a usable value")
            env[str(key)] = value or ""
        env_table.done()
    env_pass = table.strings("env_pass") or []
    token_env = table.string("token_env")
    cwd = _path(table, "cwd", base) or base
    try:
        options["arguments"] = check_options(
            command=command, url=url, env=env, env_pass=env_pass,
            results_path=options.get("results_path"),
            **{k: options[k] for k in ("tool", "query_arg", "limit_arg", "arguments",
                                       "protocol", "timeout_s", "connect_timeout_s",
                                       "max_response_bytes")})
    except ValueError as e:
        raise ConfigError(f"{where}: {e}") from None
    table.done()

    if token_env is not None:
        if url is None:
            raise ConfigError(f"{where} token_env: only for url = ...; a started server is given "
                              "what it needs through env_pass")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token_env):
            raise ConfigError(f"{where} token_env: must be the NAME of an environment variable, "
                              "not the token")
        if not os.environ.get(token_env):
            raise ConfigError(f"{where} token_env: the environment variable {token_env} is not "
                              "set (or is empty)")
        from .adapters.mcp_client import check_token
        try:
            check_token(os.environ[token_env])
        except ValueError as e:
            raise ConfigError(f"{where} token_env: the value of {token_env}: {e}") from None
    if url is not None:
        for key in ("env", "env_pass", "cwd"):
            if table.has(key):
                raise ConfigError(f"{where} {key}: only for command = [...]; a server cortex "
                                  "reaches (url = ...) is not started by it, and a token goes "
                                  "in token_env")
        from .adapters.mcp_client import check_url
        try:
            check_url(url)
        except ValueError as e:
            raise ConfigError(f"{where} url: {e}") from None
        options["url"] = url
        options["endpoint_allowlist"] = [url]
    else:
        program = command[0]
        if os.sep in program or (os.altsep and os.altsep in program):
            found = str(_resolve(program, base, f"{where} command"))
            if not (os.path.isfile(found) and os.access(found, os.X_OK)):
                raise ConfigError(f"{where} command: {found} is not an executable file")
        else:
            found = shutil.which(program)
            if found is None:
                raise ConfigError(f"{where} command: {program!r} was not found on PATH; give its "
                                  "full path")
        if not cwd.is_dir():
            raise ConfigError(f"{where} cwd: {cwd} is not a directory")
        options["command"] = [str(Path(found).absolute()), *command[1:]]
        options["cwd"] = str(cwd)
        options["env"], options["env_pass"] = env, env_pass

    def build():
        extra = {}
        if token_env is not None:
            extra["token"] = os.environ.get(token_env) or ""
            if not extra["token"]:
                raise ConfigError(f"{where} token_env: {token_env} is no longer set")
        try:
            return McpBrain(**options, **extra)
        except ValueError as e:
            raise ConfigError(f"{where}: {e}") from None
    return build


def _instantiate(where: str, ref: str, kwargs: dict, base: Path):
    module_name, _, attr = ref.partition(":")
    # A module that sits next to the config is found wherever cortex is
    # started from (appended, so it cannot shadow an installed package).
    if str(base) not in sys.path:
        sys.path.append(str(base))
    try:
        cls = getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as e:
        raise ConfigError(f"{where}: cannot import {ref}: {type(e).__name__}: {e}") from None
    return cls(**kwargs)


# ── gate, trust, tenants ─────────────────────────────────────────────────


def _gate_config(table: _Table | None, base: GateConfig, brains: set[str]) -> GateConfig:
    """`base` with whatever `table` sets. For a tenant, `base` is the
    router's gate, so a tenant that sets only `tau_low` keeps the rest. A
    `cheap_tier` or `authoritative` given here replaces the inherited one
    whole."""
    if table is None:
        return base
    where = table.where
    changes: dict[str, Any] = {}
    enabled = table.boolean("enabled")
    if enabled is not None:
        changes["enabled"] = enabled
    match_strength = table.boolean("match_strength")
    if match_strength is not None:
        changes["use_match_strength"] = match_strength
    for key in ("tau_low", "tau_high"):
        value = table.number(key, None, low=0.0, high=2.0)
        if value is not None:
            changes[key] = value
    fallback = table.string("fallback")
    if fallback is not None:
        if fallback != "fanout_all":
            brain = fallback.partition(":")[2] if fallback.startswith("single:") else None
            if brain is None:
                raise ConfigError(f'{where} fallback: must be "fanout_all" or "single:<brain>", '
                                  f"not {_show(fallback)}")
            _known([brain], brains, f"{where} fallback")
        changes["fallback"] = fallback
    tier = table.strings("cheap_tier")
    if tier is not None:
        _known(tier, brains, f"{where} cheap_tier")
        changes["cheap_tier"] = tuple(tier)
    authoritative = table.table("authoritative")
    if authoritative is not None:
        mapping: dict[str, str] = {}
        for intent in authoritative.data:
            if intent not in INTENTS:
                raise ConfigError(f"{authoritative.where} has no intent {_show(intent)}; the "
                                  "intents are " + ", ".join(INTENTS))
            brain = authoritative.string(intent)
            _known([brain], brains, f"{authoritative.where} {intent}")
            mapping[intent] = brain
        authoritative.done()
        changes["authoritative"] = mapping
    table.done()
    config = replace(base, **changes)
    if config.tau_low > config.tau_high:
        raise ConfigError(f"{where}: tau_low ({config.tau_low}) is above tau_high "
                          f"({config.tau_high}), so no signal could be in between")
    return config


def _known(names: list[str], brains: set[str], where: str) -> None:
    for name in names:
        if name not in brains:
            raise ConfigError(f"{where}: no brain named {_show(name)}; the brains are "
                              + ", ".join(sorted(brains)))


def _trust_policy(table: _Table | None) -> TrustPolicy | None:
    """The policy `table` describes, or None when there is none (the caller
    then inherits). A policy given here is the whole policy: its rules, in
    order, then (with `extend_defaults`) cortex's built-in ones, then
    `default`."""
    if table is None:
        return None
    where = table.where
    default = table.string("default", "untrusted", choices=_TIERS)
    extend = table.boolean("extend_defaults", False)
    rules: list[TrustRule] = []
    raw = table.raw("rules")
    if raw is not None:
        if not isinstance(raw, list):
            raise ConfigError(f"{where} rules: must be a list of {{pattern, tier}} tables "
                              "([[trust.rules]])")
        for i, entry in enumerate(raw, 1):
            rule = _Table(entry, f"{where} rules entry {i}")
            pattern = rule.string("pattern")
            tier = rule.string("tier", choices=_TIERS)
            if pattern is None or tier is None:
                raise ConfigError(f"{rule.where} needs a pattern and a tier")
            rule.done()
            rules.append(TrustRule(pattern=pattern, tier=Trust(tier)))
    table.done()
    if extend:
        rules.extend(DEFAULT_POLICY.rules)
    return TrustPolicy(rules=rules, default=Trust(default))


def _tenant(table: _Table, router_gate: GateConfig, brains: set[str]) -> TenantConfig:
    trust = table.table("trust")
    gate = table.table("gate")
    config = TenantConfig(trust_policy=_trust_policy(trust),
                          gate=_gate_config(gate, router_gate, brains) if gate is not None
                          else None)
    table.done()
    return config


# ── describing it ────────────────────────────────────────────────────────


def summarize(d: Deployment, telemetry: list[str] | None = None) -> list[str]:
    """What was loaded, one line per fact, for `cortex check`. `telemetry` names
    the sinks to report when the deployment was built without any."""
    router = d.router
    gate = router.gate.config
    lines = [f"config: {d.source}"]
    for name, brain in router.brains.items():
        lines.append(f"brain {name}: {d.brain_kinds.get(name, '?')}, trust ceiling "
                     f"{brain.trust.value}, lineage {brain.lineage or '(independent)'}")
        if getattr(brain, "match_strength", "") == "lexical":
            lines.append(f"brain {name}: match strength measured (lexical): "
                         + ("used by the gate" if gate.use_match_strength
                            else "not used: [gate] match_strength = false"))
        elif getattr(brain, "match_strength", ""):
            lines.append(f"brain {name}: match_strength = {brain.match_strength!r} is not one "
                         "the router measures (\"lexical\" is); its hits are not measured")
        if d.brain_kinds.get(name) == "mcp":
            lines.append(f"brain {name}: calls tool {brain.tool!r} over {brain.transport}, "
                         f"results under {(brain.origin_prefix if brain.origin_prefix is not None else name + '/')!r}")
    lines.append(f"gate: {'on' if gate.enabled else 'off'}, tau_low {gate.tau_low}, "
                 f"tau_high {gate.tau_high}, fallback {gate.fallback}, "
                 f"cheap tier {', '.join(gate.cheap_tier) or '(none)'}")
    if gate.authoritative:
        lines.append("gate: authoritative " + ", ".join(
            f"{intent} -> {brain}" for intent, brain in sorted(gate.authoritative.items())
            if brain in router.brains))
    policy = router.trust_policy
    lines.append(f"trust: {len(policy.rules)} rule(s), default {policy.default.value}")
    tenants = getattr(router, "_tenants", None)
    if isinstance(tenants, dict):
        for principal, config in sorted(tenants.items()):
            own = [k for k, v in (("gate", config.gate), ("trust policy", config.trust_policy))
                   if v is not None]
            lines.append(f"tenant {principal}: own " + (" and ".join(own) or "settings: none"))
        if getattr(router, "_strict_tenants", False):
            lines.append("tenants: strict (a principal with no entry is refused)")
    lines.append(f"router: timeout {router.timeout_s}s, "
                 f"sanitize_output={router.sanitize_output}, log_queries={router.log_queries}, "
                 f"cache={'on' if router.cache is not None else 'off'}, force modes "
                 + ("any principal" if d.allow_force_modes is None else
                    ", ".join(d.allow_force_modes) or "no one"))
    lines.append("auth: " + (f"bearer tokens, {len(d.auth.principals())} principal(s), "
                             f"{len(d.auth.admins)} admin(s)" if d.auth
                             else "none: any caller is accepted"))
    lines.append("telemetry: " + (", ".join(d.sinks if telemetry is None else telemetry) or "none"))
    lines += server_lines(d.limits, d.tokens_reload_s, d.auth is not None)
    if d.auth is not None and d.tokens_max_stale_s and d.tokens_reload_s:
        limit = max(d.tokens_max_stale_s, d.tokens_reload_s)
        lines.append(f"tokens file: fail closed: if it stays unusable for {limit:g} s, "
                     "every token is refused until it is fixed")
    elif d.tokens_max_stale_s:
        lines.append("tokens file: tokens_max_stale_s is ignored ("
                     + ("there is no tokens file" if d.auth is None
                        else "the file is not followed") + ")")
    lines.append(f"serve: http://{d.host}:{d.port}  streaming={d.streaming} mcp={d.mcp}"
                 + (f" allowed_origins={list(d.allowed_origins)}" if d.allowed_origins else "")
                 + (f" allowed_hosts={list(d.allowed_hosts)}" if d.allowed_hosts else ""))
    return lines


def server_lines(limits: ServerLimits, reload_s: float | None, tokens: bool = True) -> list[str]:
    """What the server will do about limits, for `cortex check` and the banner
    of `cortex serve`."""
    lines = []
    if tokens:
        lines.append("tokens file: " + (f"a change is applied within {reload_s:g} s (a file that "
                                        "cannot be read, does not parse or holds no token is "
                                        "ignored: the last good tokens stay, and it is logged)"
                                        if reload_s is not None
                                        else "read once, when the server starts"))
    lines.append("connections: " + (f"at most {limits.max_connections} open "
                                    "(a connection still sending its request makes room for "
                                    "a new one when full)"
                                    if limits.max_connections else "no cap"))
    lines.append("running at once per caller: "
                 + (f"at most {limits.max_inflight_per_caller}" if limits.max_inflight_per_caller
                    else "no limit"))
    if limits.callers:
        lines.append("callers with limits of their own: " + ", ".join(sorted(limits.callers)))
    lines.append("rate limit: " + (f"{limits.rate_limit_per_s:g} recall(s) a second per "
                                   f"caller, burst "
                                   f"{limiter_burst(limits):g}" if limits.rate_limit_per_s
                                   else "none"))
    return lines


def limiter_burst(limits: ServerLimits) -> float:
    """The default bucket size (0 with no server-wide rate)."""
    from .limits import RateLimiter
    if limits.rate_limit_per_s is None:
        return 0.0
    return RateLimiter(limits.rate_limit_per_s, limits.rate_limit_burst).burst


def problems(d: Deployment) -> list[str]:
    """Things that load fine and will not do what they look like they do.
    `cortex check` prints them, and `cortex serve` and `cortex mcp` print them
    when they start."""
    from .router.config import COMPETENCE_BAR
    router = d.router
    gate = router.gate.config
    found: list[str] = []
    if d.limits.max_connections:
        try:
            import resource
            soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        except (ImportError, ValueError, OSError):
            soft = -1
        if 0 < soft < d.limits.max_connections + 64:
            found.append(f"[server] max_connections = {d.limits.max_connections} is close to the "
                         f"limit of {soft} open files for this process (each connection, and "
                         "each brain's files, use one): raise the limit (ulimit -n) or lower "
                         "the cap, or connections will fail before the cap is reached")
    if d.auth is not None:
        unknown = sorted(set(d.limits.callers) - set(d.auth.principals()))
        if unknown:
            found.append(f"[server.callers] names principals that have no token: {unknown} "
                         "(check for a typo; their limits never apply)")
    if d.limits.callers and d.auth is None:
        found.append("[server.callers] limits apply to principals, and with no tokens there are "
                     "none: they do nothing (callers are told apart by address)")
    if (d.limits.rate_limit_per_s or any(c.rate_limit_per_s for c in d.limits.callers.values())) \
            and d.auth is None:
        found.append("[server] rate_limit_per_s with no tokens limits by client address; behind "
                     "a reverse proxy every client has the proxy's address and shares one "
                     "allowance. Use tokens, or limit at the proxy")
    for name, brain in router.brains.items():
        own = getattr(brain, "timeout_s", None)
        if d.brain_kinds.get(name) == "mcp" and own is not None and own > router.timeout_s:
            found.append(f"brain {name}: timeout_s = {own:g} is longer than the router's "
                         f"{router.timeout_s:g}: a call the router has given up on keeps its "
                         "thread until then. Set it to the router's or less")
    if gate.enabled and not any(b in router.brains for b in gate.cheap_tier):
        found.append("none of the gate's cheap-tier brains is configured, so the gate asks only "
                     "the first brain; set [gate] cheap_tier to the names of your brains")
    absent = sorted((intent, brain) for intent, brain in gate.authoritative.items()
                    if brain not in router.brains)
    if gate.enabled and absent:
        found.append("[gate.authoritative] names brains that are not configured ("
                     + ", ".join(f"{intent} -> {brain}" for intent, brain in absent)
                     + "): those intents get no single-brain shortcut. Set [gate.authoritative] "
                     "to your own brains (the defaults name the demo brains kg and ompa)")
    for intent, brain in sorted(gate.authoritative.items()):
        if brain in router.brains and router.brains[brain].competence.get(intent, 0.0) < COMPETENCE_BAR:
            found.append(f"[gate.authoritative] {intent} = {brain!r} is never used: {brain} "
                         f"declares competence {router.brains[brain].competence.get(intent, 0.0):g} "
                         f"for {intent}, and the gate needs at least {COMPETENCE_BAR:g} "
                         f"(set [brains.{brain}.competence] {intent})")
    tenants = getattr(router, "_tenants", None)
    if d.auth is not None:
        if isinstance(tenants, dict):
            issued = set(d.auth.principals())
            for principal in sorted(set(tenants) - issued):
                found.append(f"tenant {principal!r} has no token: no caller can be that principal "
                             "(a typo? the tokens file names " + ", ".join(sorted(issued)) + ")")
            if not getattr(router, "_strict_tenants", False):
                for principal in sorted(issued - set(tenants) - d.auth.admins):
                    found.append(f"principal {principal!r} has a token but no [tenants.{principal}]: "
                                 "it runs under the router's own policy and gate (set "
                                 "strict_tenants to refuse such callers)")
        if d.metrics is not None and not d.auth.admins:
            found.append("metrics are on but no principal in the tokens file is an admin, so "
                         "nobody can read /metrics")
    elif d.metrics is not None:
        found.append("metrics are on and there is no auth: /metrics is open to any caller")
    if d.host not in ("127.0.0.1", "localhost", "::1") and d.auth is None:
        found.append(f"[server] host = {d.host!r} and no tokens file: `cortex serve` will refuse "
                     "to start (pass --no-auth to accept that)")
    return found
