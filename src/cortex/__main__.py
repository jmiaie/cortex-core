"""cortex CLI.

    cortex recall  "Alice Acme" [--gate auto|off|force_fanout] [--accuracy normal|high]
    cortex serve   [--config cortex.toml] [--host H] [--port N] [--tokens-file tokens.json]
                   [--tokens-reload-s S] [--max-connections N] [--rate-limit-per-s R]
    cortex mcp     [--config cortex.toml] [--principal NAME]   # MCP on stdin/stdout
    cortex check   --config cortex.toml [--recall "query"]     # validate a config
    cortex token   [--digest]                                  # make a bearer token
    cortex bench   [--corpus synthetic|stdlib] [--engines stub|real|both] [--seed N]
    cortex analyze events.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import Router
from .adapters import KgBrain, LocusBrain, OmpaBrain


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cortex")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("recall", help="One-shot recall query")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--gate", default="auto",
                   choices=["auto", "off", "force_fanout"])
    p.add_argument("--accuracy", choices=["normal", "high"], default=None)
    p.add_argument("--deadline-ms", type=float, default=None)

    p = sub.add_parser(
        "serve", help="Run the HTTP server",
        description="Serve /health, /tools, POST /recall and POST /mcp (and, if the "
                    "config asks, /recall/stream and /metrics). With --config it serves "
                    "the deployment the file describes; without one, the built-in demo "
                    "brains (a few sample documents), for trying the API.")
    p.add_argument("--config", default=os.environ.get("CORTEX_CONFIG"),
                   help="deployment config (TOML, see examples/cortex.toml); also read "
                        "from $CORTEX_CONFIG")
    p.add_argument("--host", default=None, help="address to listen on (default 127.0.0.1, "
                   "or the config's)")
    p.add_argument("--port", type=_port, default=None,
                   help="port to listen on (default 8765, or the config's)")
    p.add_argument("--tokens-file", default=None,
                   help="JSON file of bearer tokens (see cortex.auth). Overrides "
                        "$CORTEX_TOKENS_FILE, which overrides the config's. Without any, "
                        "the server accepts any caller.")
    p.add_argument("--no-auth", action="store_true",
                   help="allow listening beyond localhost without a tokens file")
    p.add_argument("--tokens-reload-s", type=float, default=None, metavar="S",
                   help="follow the tokens file: apply a changed one within S seconds "
                        "(default 1, or the config's; 0 reads it once)")
    p.add_argument("--max-connections", type=int, default=None, metavar="N",
                   help="open connections the server holds at once (default 256, or the "
                        "config's; 0 means no cap, and also turns off the 20 s limit on "
                        "how long a request may take to arrive)")
    p.add_argument("--rate-limit-per-s", type=float, default=None, metavar="R",
                   help="recalls per second per caller (default: no limit, or the config's; "
                        "0 turns it off). With no tokens the caller is its address, so "
                        "behind a reverse proxy everyone is one caller.")
    p.add_argument("--max-inflight-per-caller", type=int, default=None, metavar="N",
                   help="recalls one caller may have running at once, so one tenant cannot "
                        "hold every connection with slow ones (default: no limit, or the "
                        "config's; 0 turns it off)")
    p.add_argument("--rate-limit-burst", type=float, default=None, metavar="N",
                   help="how many recalls a caller may make at once (default: twice the "
                        "rate, at least 5)")

    p = sub.add_parser(
        "mcp", help="Run an MCP server on stdin/stdout (for agents that launch it)",
        description="Serve the `recall` tool over the Model Context Protocol on "
                    "stdin/stdout. An agent that launches subprocess servers (Claude "
                    "Desktop, OpenClaw, Hermes and others) runs this command. The process "
                    "belongs to whoever launched it, so there is no authentication; every "
                    "call runs as --principal. Logs go to stderr. Over HTTP the same "
                    "server is `cortex serve`, at POST /mcp.")
    p.add_argument("--config", default=os.environ.get("CORTEX_CONFIG"),
                   help="deployment config (TOML, see examples/cortex.toml); also read "
                        "from $CORTEX_CONFIG. Without one: the built-in demo brains.")
    p.add_argument("--principal", default=None,
                   help="the principal every call runs as (default: the config's, "
                        "else none)")
    p.add_argument("--workers", type=int, default=None,
                   help="tool calls that may run at once, 1 to 64 (default: the config's, "
                        "else 8)")

    p = sub.add_parser(
        "check", help="Load a config and say what it describes, without serving",
        description="Validate a deployment config: every key and value is checked, the "
                    "brains are created, and a summary is printed. Exit status 0 if it "
                    "can be served, 2 if not. With --recall, also run one query "
                    "through it and print the answer, as a smoke test.")
    p.add_argument("--config", default=os.environ.get("CORTEX_CONFIG"))
    p.add_argument("--recall", metavar="QUERY", default=None,
                   help="also run this query and print what comes back, brain by brain. "
                        "Nothing is recorded in telemetry.")
    p.add_argument("--principal", default=None,
                   help="the principal --recall runs as (default: none, which a config "
                        "with strict_tenants refuses)")
    p.add_argument("--host", default=None, help="check the address `cortex serve --host` would use")
    p.add_argument("--port", type=_port, default=None)
    p.add_argument("--tokens-file", default=None,
                   help="check this tokens file as `cortex serve --tokens-file` would load it "
                        "(use it to check a new file before putting it in place)")
    p.add_argument("--no-auth", action="store_true")
    p.add_argument("--tokens-reload-s", type=float, default=None, metavar="S",
                   help="follow the tokens file: apply a changed one within S seconds "
                        "(default 1, or the config's; 0 reads it once)")
    p.add_argument("--max-connections", type=int, default=None, metavar="N",
                   help="open connections the server holds at once (default 256, or the "
                        "config's; 0 means no cap)")
    p.add_argument("--rate-limit-per-s", type=float, default=None, metavar="R",
                   help="recalls per second per caller (default: no limit, or the config's; "
                        "0 turns it off). With no tokens the caller is its address, so "
                        "behind a reverse proxy everyone is one caller.")
    p.add_argument("--max-inflight-per-caller", type=int, default=None, metavar="N",
                   help="recalls one caller may have running at once, so one tenant cannot "
                        "hold every connection with slow ones (default: no limit, or the "
                        "config's; 0 turns it off)")
    p.add_argument("--rate-limit-burst", type=float, default=None, metavar="N",
                   help="how many recalls a caller may make at once (default: twice the "
                        "rate, at least 5)")

    p = sub.add_parser(
        "token", help="Make a bearer token, or the digest of one",
        description="`cortex token` prints a new random token for a tokens file (see "
                    "cortex.auth). `cortex token --digest` reads a token from stdin and "
                    "prints its sha256 digest, which can go in the tokens file instead of "
                    "the token, so the file is not itself a credential.")
    p.add_argument("--digest", action="store_true",
                   help="read a token on stdin and print its digest")

    p = sub.add_parser("bench", help="Run the default ablation sweep")
    from .bench.__main__ import add_arguments as _bench_arguments
    _bench_arguments(p)

    p = sub.add_parser("analyze", help="Summarize a JSONL telemetry file")
    p.add_argument("path")

    args = ap.parse_args(argv)
    return _DISPATCH[args.cmd](args)


def _default_router() -> Router:
    return Router({"locus": LocusBrain(), "ompa": OmpaBrain(), "kg": KgBrain()})


def _cmd_recall(args) -> int:
    r = _default_router()
    try:
        resp = r.recall(args.query, limit=args.limit, gate=args.gate,
                        accuracy_hint=args.accuracy, deadline_ms=args.deadline_ms)
        out = {
            "intent": resp.intent,
            "confidence": resp.confidence,
            "raw_confidence": resp.raw_confidence,
            "escalated": resp.escalated,
            "brains_called": resp.brains_called,
            "latency_ms": round(resp.latency_ms, 2),
            "results": [{"origin": x.origin, "brain": x.brain,
                         "trust": x.metadata.get("trust"), "text": x.text}
                        for x in resp.results],
            "corroboration": resp.corroboration,
            "conflicts": resp.conflicts,
        }
        print(json.dumps(out, default=str, indent=2))
    finally:
        r.close()
    return 0


class _TerminateAsInterrupt:
    """While active, SIGTERM (a service stopping) and SIGHUP (a terminal or ssh
    session closing) stop the command the way Ctrl-C does, so the cleanup after
    it runs (the router closes, brains end the servers they started, stdout is
    given back) instead of the process being killed in the middle of it."""

    def __enter__(self):
        import signal

        def interrupt(signum, frame):
            raise KeyboardInterrupt

        self._previous = {}
        for name in ("SIGTERM", "SIGHUP"):
            number = getattr(signal, name, None)
            if number is None:
                continue
            try:
                self._previous[number] = signal.signal(number, interrupt)
            except (ValueError, OSError):       # not the main thread
                pass
        return self

    def __exit__(self, *exc):
        import signal
        for number, previous in self._previous.items():
            try:
                signal.signal(number, previous)
            except (ValueError, OSError):
                pass
        return False


def _is_loopback(host: str) -> bool:
    """`localhost` or a loopback address of either family."""
    import ipaddress
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _port(text: str) -> int:
    try:
        port = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a port number") from None
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"{port} is not a port from 0 to 65535")
    return port


def _read_plan(command: str, path: str | None):
    """-> (Plan, None), (None, None) when no config was asked for, or
    (None, exit status) after printing why the config cannot be used. Nothing
    is created: the plan is only what the file says."""
    if path is None:
        return None, None
    # Given but empty (`--config ""`, `CORTEX_CONFIG=`) is a broken invocation,
    # not a request for the demo brains.
    if not path.strip():
        print(f"cortex {command}: the config path is empty. Unset it to run the demo "
              "brains.", file=sys.stderr)
        return None, 2
    from .config import ConfigError, parse
    try:
        return parse(path), None
    except ConfigError as e:
        print(f"cortex {command}: {e}", file=sys.stderr)
        return None, 2


def _serving(command: str, args, plan):
    """The address and auth `cortex serve` would use, from flags, then the
    environment, then the config; and what is wrong with them. One function
    for `serve` and `check`, so `check` cannot say a configuration is fine
    that `serve` refuses.

    -> (host, port, auth, tokens_note, error)  where `error` is None or the
    reason to refuse, and the rest are valid only without one."""
    from .config import ConfigError
    host = args.host if args.host is not None else (plan.host if plan else "127.0.0.1")
    port = args.port if args.port is not None else (plan.port if plan else 8765)
    if any(c.isspace() or not c.isprintable() for c in host):
        return host, port, None, "", f"{host!r} is not a host name or address"
    flag, env = getattr(args, "tokens_file", None), os.environ.get("CORTEX_TOKENS_FILE")
    given = flag if flag is not None else env
    auth, note = None, "none"
    if given is not None:
        # Given but empty (`--tokens-file ""`, `CORTEX_TOKENS_FILE=`) is a
        # broken configuration, not a request to run without auth.
        if not given.strip():
            return host, port, None, "", ("the tokens file path is empty; refusing to start "
                                          "without auth. Unset it to run without auth.")
        label = "--tokens-file" if flag is not None else "$CORTEX_TOKENS_FILE"
        try:
            from .auth import TokenAuth
            auth = TokenAuth.from_file(given)
        except (OSError, ValueError) as e:
            return host, port, None, "", f"cannot load tokens from {given} ({label}): {e}"
        note = f"{given} (from {label})"
    elif plan is not None and plan.tokens_file is not None:
        try:
            auth = plan.load_auth()
        except ConfigError as e:
            return host, port, None, "", str(e)
        note = f"{plan.tokens_file} (from the config)"
    if auth is None and not _is_loopback(host) and not getattr(args, "no_auth", False):
        return host, port, None, "", (
            f"refusing to listen on {host} without auth: anyone who can reach it could call "
            "it. Pass --tokens-file (or set [server] tokens_file), or --no-auth to accept that.")
    return host, port, auth, note, None


def _server_settings(args, plan):
    """The limits and the tokens-file reload interval `cortex serve` would
    use: the flags, then the config, then the defaults. -> (limits, reload_s,
    error). One function for `serve` and `check`; its messages name the flag."""
    from .auth import MAX_RELOAD_S, MIN_RELOAD_S
    from .limits import (DEFAULT_MAX_CONNECTIONS, DEFAULT_TOKENS_RELOAD_S, MAX_BURST,
                         MAX_PER_S, ServerLimits)
    base = plan.limits if plan is not None else ServerLimits(
        max_connections=DEFAULT_MAX_CONNECTIONS)
    reload_s = plan.tokens_reload_s if plan is not None else DEFAULT_TOKENS_RELOAD_S
    if args.tokens_reload_s is not None:
        if not (args.tokens_reload_s == 0
                or MIN_RELOAD_S <= args.tokens_reload_s <= MAX_RELOAD_S):
            return None, None, (f"--tokens-reload-s must be 0 (read the file once) or from "
                                f"{MIN_RELOAD_S:g} to {MAX_RELOAD_S:g} seconds")
        reload_s = args.tokens_reload_s or None
    connections = base.max_connections
    if args.max_connections is not None:
        if not 0 <= args.max_connections <= 1_000_000:
            return None, None, "--max-connections must be from 0 (no cap) to 1000000"
        connections = args.max_connections
    per_s = base.rate_limit_per_s
    if args.rate_limit_per_s is not None:
        if not 0 <= args.rate_limit_per_s <= MAX_PER_S:
            return None, None, (f"--rate-limit-per-s must be 0 (no limit) or a number above 0 "
                                f"and at most {MAX_PER_S:g}")
        per_s = args.rate_limit_per_s or None
    inflight = base.max_inflight_per_caller
    if args.max_inflight_per_caller is not None:
        if not 0 <= args.max_inflight_per_caller <= 1_000_000:
            return None, None, "--max-inflight-per-caller must be from 0 (no limit) to 1000000"
        inflight = args.max_inflight_per_caller
    burst = base.rate_limit_burst
    if args.rate_limit_burst is not None:
        if not 1 <= args.rate_limit_burst <= MAX_BURST:
            return None, None, f"--rate-limit-burst must be from 1 to {MAX_BURST}"
        burst = args.rate_limit_burst
    if per_s is None:
        if args.rate_limit_burst is not None:
            return None, None, ("--rate-limit-burst needs a rate: --rate-limit-per-s, or "
                                "rate_limit_per_s in the config")
        burst = None                  # a configured burst goes with the rate it was given for
    try:
        limits = ServerLimits(max_connections=connections, rate_limit_per_s=per_s,
                              rate_limit_burst=burst, max_inflight_per_caller=inflight,
                              callers=dict(base.callers))
    except ValueError as e:           # not reachable past the checks above
        return None, None, str(e)
    return limits, reload_s, None


def _print_problems(command: str, deployment) -> None:
    from .config import problems
    for line in problems(deployment):
        print(f"cortex {command}: warning: {line}", file=sys.stderr)


def _cmd_serve(args) -> int:
    plan, status = _read_plan("serve", args.config)
    if status is not None:
        return status
    host, port, auth, note, error = _serving("serve", args, plan)
    if error is not None:
        print(f"cortex serve: {error}", file=sys.stderr)
        return 2
    limits, reload_s, error = _server_settings(args, plan)
    if error is not None:
        print(f"cortex serve: {error}", file=sys.stderr)
        return 2
    router = deployment = None
    try:
        from .interfaces.mcp_protocol import McpServer
        if plan is not None:
            from .config import ConfigError
            try:
                deployment = plan.build(auth=auth)
            except ConfigError as e:
                print(f"cortex serve: {plan.source}: {e}", file=sys.stderr)
                return 2
            router = deployment.router
            _print_problems("serve", deployment)
        else:
            router = _default_router()
        mcp = (McpServer(router, progress=deployment.mcp_progress if deployment else True)
               if (deployment.mcp if deployment else True) else None)
        streaming = deployment.streaming if deployment else False
        metrics = deployment.metrics if deployment else None
        origins = deployment.allowed_origins if deployment else ()
        hosts = deployment.allowed_hosts if deployment else ()
        if auth is not None and reload_s:
            from .server import follow_tokens
            stale = plan.tokens_max_stale_s if plan is not None else None
            effective = max(stale, reload_s) if stale else None    # never under one look
            follow_tokens(auth, reload_s, router=router, metrics=metrics, max_stale_s=effective)
            if effective:
                print(f"cortex serve: tokens file: fail closed after {effective:g} s unusable",
                      file=sys.stderr)
        elif auth is not None and plan is not None and plan.tokens_max_stale_s:
            print("cortex serve: warning: tokens_max_stale_s is ignored: the tokens file is "
                  "not followed (--tokens-reload-s 0)", file=sys.stderr)
        mode = (f"bearer-token auth, {len(auth.principals())} principal(s) from {note}" if auth
                else "NO AUTH: any caller is accepted")
        what = f"the deployment in {plan.source}" if plan else "the demo brains"
        print(f"cortex serving {what} on http://{host}:{port}  [{mode}]  "
              "(Ctrl-C to stop)", file=sys.stderr)
        from .config import server_lines
        for line in server_lines(limits, reload_s, auth is not None):
            print(f"cortex serve: {line}", file=sys.stderr)
        try:
            with _TerminateAsInterrupt():
                if streaming:
                    from .streaming_server import serve_streaming
                    serve_streaming(router, host=host, port=port, auth=auth, metrics=metrics,
                                    mcp=mcp, allowed_origins=origins, allowed_hosts=hosts,
                                    limits=limits)
                else:
                    from .server import serve
                    serve(router, host=host, port=port, auth=auth, metrics=metrics, mcp=mcp,
                          allowed_origins=origins, allowed_hosts=hosts, limits=limits)
        except OSError as e:     # the port is taken, the address is not ours, no such host
            print(f"cortex serve: cannot listen on {host}:{port}: {e.strerror or e}",
                  file=sys.stderr)
            return 2
        return 0
    finally:
        if auth is not None:
            auth.close()                  # stops the thread that follows a tokens file
        if deployment is not None:
            deployment.close()
        elif router is not None:
            router.close()


def _cmd_mcp(args) -> int:
    import logging

    from .config import ConfigError
    from .interfaces.mcp_protocol import McpServer
    from .interfaces.mcp_stdio import run
    from .validation import valid_principal
    if args.workers is not None and not 1 <= args.workers <= 64:
        print("cortex mcp: --workers must be from 1 to 64", file=sys.stderr)
        return 2
    if args.principal is not None and not valid_principal(args.principal):
        print("cortex mcp: --principal must be 1 to 200 printable characters with no "
              "whitespace", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="cortex mcp: %(levelname)s %(message)s")
    if sys.stdin is None or sys.stdout is None:
        print("cortex mcp: stdin and stdout must be open: this speaks MCP over them",
              file=sys.stderr)
        return 2
    # A parent that sets O_NONBLOCK on its end of a pipe sets it on the shared
    # file description, ours included. A non-blocking read that finds nothing
    # looks like end of input, and a non-blocking write to a slow reader
    # fails: both would end the session.
    for fd in (0, 1):
        try:
            os.set_blocking(fd, True)
        except (OSError, ValueError):
            pass
    # Before anything is loaded or created: a brain that prints while it is
    # being made must not write into the protocol stream either.
    out, release = _claim_stdout()
    deployment = router = None
    try:
        plan, status = _read_plan("mcp", args.config)
        if status is not None:
            return status
        if plan is not None:
            try:
                deployment = plan.build()
            except ConfigError as e:
                print(f"cortex mcp: {plan.source}: {e}", file=sys.stderr)
                return 2
            router = deployment.router
            _print_problems("mcp", deployment)
        else:
            router = _default_router()
        workers = args.workers if args.workers is not None else (
            plan.mcp_workers if plan else 8)
        principal = args.principal if args.principal is not None else (
            plan.mcp_principal if plan else None)
        what = f"the deployment in {plan.source}" if plan else "the demo brains"
        print(f"cortex mcp: serving {what} on stdin/stdout (principal={principal or 'none'})",
              file=sys.stderr)
        with _TerminateAsInterrupt():
            run(McpServer(router, progress=deployment.mcp_progress if deployment else True),
                sys.stdin.buffer, out, principal=principal,
                workers=workers)
    except KeyboardInterrupt:
        pass
    finally:
        release()
        if deployment is not None:
            deployment.close()
        elif router is not None:
            router.close()
    return 0


def _claim_stdout():
    """-> (a binary stream for protocol messages, a function that gives
    stdout back).

    The protocol owns stdout, so nothing else may write to it: not a brain
    that prints, and not a child process or native code, which write to the
    file descriptor and not to `sys.stdout`. So the descriptor is duplicated
    for the protocol and descriptor 1 is pointed at stderr. Where stdout has
    no descriptor (an embedded or replaced stream) only `sys.stdout` is
    redirected."""
    real = sys.stdout
    try:
        fd, err_fd = real.fileno(), sys.stderr.fileno()
        real.flush()
        saved = os.dup(fd)
        os.dup2(err_fd, fd)
        out = os.fdopen(os.dup(saved), "wb")
    except (AttributeError, ValueError, OSError):
        sys.stdout = sys.stderr

        def restore_python_level() -> None:
            sys.stdout = real
        return real.buffer, restore_python_level
    # Descriptor 1 is now stderr, but `real` still buffers what is printed to
    # it when stdout is a pipe, and would write that to whatever descriptor 1
    # is at exit. So Python-level prints go to stderr's own stream while the
    # protocol runs, and anything already buffered is flushed while descriptor
    # 1 still points at stderr, before it is given back.
    sys.stdout = sys.stderr

    def release() -> None:
        try:
            real.flush()
        except (OSError, ValueError):
            pass
        sys.stdout = real
        try:
            out.close()           # may fail flushing to a client that has gone
        except OSError:
            pass
        os.dup2(saved, fd)
        os.close(saved)
    return out, release


def _cmd_check(args) -> int:
    from .config import ConfigError, problems, summarize
    if args.config is None:
        print("cortex check: pass --config (or set $CORTEX_CONFIG)", file=sys.stderr)
        return 2
    plan, status = _read_plan("check", args.config)
    if status is not None:
        return status
    host, port, auth, note, error = _serving("check", args, plan)
    limits, reload_s, settings_error = _server_settings(args, plan)
    lines: list[str] = []
    deployment = None
    code = 0
    try:
        # No telemetry: a smoke test must not write into the data the gate is
        # tuned from, and checking a config must not create files.
        try:
            deployment = plan.build(auth=auth, telemetry=False)
        except ConfigError as e:
            print(f"cortex check: {plan.source}: {e}", file=sys.stderr)
            return 2
        deployment.host, deployment.port = host, port
        if limits is not None:
            deployment.limits, deployment.tokens_reload_s = limits, reload_s
        lines += summarize(deployment, telemetry=_planned_sinks(plan))
        if auth is not None:
            lines.append(f"tokens: {note}")
        lines += [f"warning: {w}" for w in problems(deployment)]
        if error is not None:
            lines.append(f"error: `cortex serve` would refuse to start: {error}")
            code = 2
        if settings_error is not None:
            lines.append(f"error: `cortex serve` would refuse to start: {settings_error}")
            code = 2
        if args.recall is not None:
            with _TerminateAsInterrupt():            # a stopped check still ends what it started
                code = max(code, _smoke_recall(deployment, args, lines))
    finally:
        if deployment is not None:
            deployment.close()
    try:
        print("\n".join(lines))
        sys.stdout.flush()
    except BrokenPipeError:      # `cortex check | head`: the reader has what it wanted
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except (OSError, ValueError):
            pass
    return code


def _planned_sinks(plan) -> list[str]:
    sinks = []
    if plan.jsonl is not None:
        sinks.append(f"jsonl:{plan.jsonl}")
    if plan.sqlite is not None:
        sinks.append(f"sqlite:{plan.sqlite}")
    if plan.metrics:
        sinks.append("prometheus")
    return sinks


def _smoke_recall(deployment, args, lines: list[str]) -> int:
    from .adapters.mcp_client import clean        # text from stores is shown without its controls
    try:
        resp = deployment.router.recall(args.recall, principal=args.principal)
    except Exception as e:
        lines.append(f"error: the recall failed: {type(e).__name__}: {clean(e, 300)}")
        return 2
    lines.append(f"recall {args.recall!r}: intent {resp.intent}, confidence "
                 f"{resp.confidence:.2f}, brains asked {', '.join(resp.brains_called) or 'none'}"
                 f"{' (escalated)' if resp.escalated else ''}")
    code = 0
    for outcome in resp.brain_outcomes:
        ok = outcome.get("status") == "ok"
        lines.append(f"  brain {outcome.get('brain')}: {outcome.get('status')}, "
                     f"{outcome.get('count', 0)} result(s)")
        if not ok:
            why = getattr(deployment.router.brains.get(outcome.get("brain")), "last_error", None)
            lines.append(f"error: brain {clean(outcome.get('brain'), 40)} did not answer "
                         f"({outcome.get('status')}); "
                         + (f"its last error: {clean(why, 200)}" if why else "see the log for why"))
            code = 2
    for r in resp.results:
        lines.append(f"  {clean(r.origin, 120)} [{clean(r.brain, 40)}, {r.metadata.get('trust')}] "
                     f"{clean(r.text, 100)}")
    if not resp.results:
        lines.append("  (no results)")
    return code


def _cmd_token(args) -> int:
    from .auth import new_token, token_digest
    if not args.digest:
        print(new_token())
        return 0
    token = sys.stdin.readline().strip()
    if not token:
        print("cortex token: no token on stdin", file=sys.stderr)
        return 2
    print(token_digest(token))
    return 0


def _cmd_bench(args) -> int:
    from .bench.__main__ import run_cli
    return run_cli(args)


def _cmd_analyze(args) -> int:
    from .analysis import render_summary, summarize
    from .telemetry import load_jsonl
    events = list(load_jsonl(args.path))
    print(render_summary(summarize(events)))
    return 0


_DISPATCH = {
    "recall": _cmd_recall,
    "serve": _cmd_serve,
    "mcp": _cmd_mcp,
    "check": _cmd_check,
    "token": _cmd_token,
    "bench": _cmd_bench,
    "analyze": _cmd_analyze,
}


def cli() -> None:
    """The entry point of the `cortex` command and of `python -m cortex`.

    The router cannot stop a brain that is still running when it gives up on
    it, and Python waits for every such worker thread before it will exit, so
    a brain stuck for a minute would keep a finished `cortex mcp` alive for a
    minute. When non-daemon threads are still running after the command is
    done, exit without waiting for them."""
    import threading
    code = main()
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except (OSError, ValueError):
        pass
    stragglers = [t for t in threading.enumerate()
                  if t is not threading.main_thread() and t.is_alive() and not t.daemon]
    if stragglers:
        os._exit(code if isinstance(code, int) else 1)
    sys.exit(code)


if __name__ == "__main__":
    cli()
