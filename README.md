# Cortex

**Multi-brain memory recall with a cost-benefit routing gate.**

Cortex classifies query intent, routes via a cheap cost-benefit gate (single authoritative brain, cheap subset, or full fan-out), fuses results with RRF, and escalates to lineage-aware competence-weighted consensus when confidence is low.

Built as the consolidation of the **OMPA + Locus + Pliamem** agent-brain direction (first-party Micap AI / Jeff Milam). Third-party OpenClaw / GBrain / Hermes appear only via compat interfaces (not vendored).

| | |
|---|---|
| Status | Library + CLI + stdlib HTTP/SSE server — **not** a hosted SaaS |
| Tests | **2056** passed with everything installed; **1952** passed, 15 skipped with none of the optional packages (see "Run tests") |
| Python | >= 3.11 · **no required runtime deps** (stdlib only) |
| Next | [`docs/NEXT.md`](docs/NEXT.md) · what has been built, by area: [`ROADMAP.md`](ROADMAP.md) |

## What it is, in a minute

You have several places that remember things (a notes vault, a document index, a small knowledge graph). Cortex sits in front of them and answers one question: *what do we know about this?* It asks the right places, merges the answers into one ranked list, and says how confident it is. Two things make it different from "ask everything and concatenate":

- **It spends effort where it pays.** A cheap first look usually suffices; only when that first answer is unclear (or comes from a source it should not rely on alone) does cortex ask every place and cross-check them. That decision is the **gate**.
- **It keeps track of who wrote what.** Every result is labelled with how far its source is trusted, and text that came from outside is treated as untrusted when it is handed to a language model.

The words you will meet:

| Term | Meaning |
|---|---|
| **brain** | One place that can be searched (Locus, OMPA, a knowledge graph, another MCP server, your own class). Each has a name, a `trust` ceiling and a `lineage`. |
| **intent** | The kind of question: `factual`, `relational`, `conceptual`, `synthesis` or `ambiguous`. Each brain declares how good it is at each (its `competence`). |
| **gate** | The cost-benefit rule that picks which brains to ask first and whether to widen. **Escalation** is the widening: ask the rest and cross-check. |
| **lineage** | Brains that read the same underlying corpus share one, so two views of one vault do not count as two independent witnesses. |
| **origin** | Where a result came from, usually a file path like `people/alice.md`. Trust is decided from it. |
| **trust tier** | `system`, `internal`, `shared`, `external`, `untrusted`, most to least trusted; a policy maps origins to tiers. |
| **principal** | The caller's identity (a string such as `acme`). Over HTTP it comes from the bearer token. Per-tenant settings, permission to use expensive modes, and the cache key off it. |
| **tenant** | A principal that has its own trust policy and/or gate settings. Tenants share the same brains. |

To try it: `pip install -e .`, then `cortex recall "Alice Acme"` (a few sample documents), or `cortex serve` and `curl -s localhost:8765/recall -d '{"query": "Alice Acme"}'`.

## Origin

Cortex began as a subdirectory of an earlier private repository and was split out with its history; this repository starts from the result as a single commit.

## Install

```bash
git clone https://github.com/jmiaie/cortex-core && cd cortex-core
python -m pip install -e ".[dev]"
# Sibling clones (preferred). jmiaie/locus's distribution name is
# locus-rag — do not pip install the unrelated PyPI project named "locus".
#   git clone https://github.com/jmiaie/locus ../locus
#   git clone https://github.com/jmiaie/ompa ../ompa
#   python -m pip install -r requirements-local-brains.txt
# Or the released packages from PyPI (locus-rag, ompa):
#   python -m pip install -e ".[dev,locus,ompa]"
```

| Extra | Package | Role |
|---|---|---|
| `cortex[dev]` | pytest | Test suite |
| `cortex[conformance]` | the official [MCP SDK](https://pypi.org/project/mcp/) (`mcp`) | Test-only: drives cortex's MCP server with the SDK's client. Nothing in cortex imports it; without it those tests skip |
| `cortex[locus]` | [`jmiaie/locus`](https://github.com/jmiaie/locus) (`locus-rag`) | Real Locus retrieval brain |
| `cortex[ompa]` | [`jmiaie/ompa`](https://github.com/jmiaie/ompa) | Real OMPA search brain |

Trust with the real brains: a result's origin is its file path relative to the vault, and the trust policy classifies that string. With the default policy, anything under `people/`, `notes/`, `docs/` or `kg/` is `internal` and is not injection-neutralized. Point these adapters at your own vault as they are; for a store of third-party content pass `trust=Trust.EXTERNAL, origin_prefix="web/"` so its results resolve to the external tier.

Pliamem informs the shared Brain / failure-isolation design; it is not a pip dependency of this tree.

## Run tests

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

Expect **2056** passed (and one expected failure, a live IPv6 test that cannot run where there is no IPv6 loopback) with Locus, OMPA and the MCP SDK all installed. Without them the tests that need them skip: **2044** passed and 12 skipped without Locus/OMPA (2045 where the IPv6 test can run, as on CI; the real-engine tests in `tests/test_locus_engine.py`, `tests/test_ompa_engine.py`, `tests/test_bench_real.py`, `tests/test_stdlib_bench.py`, `tests/test_match_strength_gaps.py` and one in `tests/test_config.py`); **1964** passed and 3 skipped without the SDK (`pip install -e ".[dev,conformance]"` adds it, and `tests/test_mcp_conformance.py`, `tests/test_mcp_client_sdk.py` and `tests/test_mcp_progress_gaps.py` are those three skips); with neither, **1952** passed and 15 skipped. Locus and OMPA come from `requirements-local-brains.txt` or `pip install -e ".[dev,locus,ompa]"`. CI's `real-engines` job installs all three and fails if any test is skipped there.

`examples/demo_recall.py` runs gate → RRF → consensus on `LocusEngineBrain` and `OmpaEngineBrain` against a tiny fixture vault. It exits non-zero if those packages are missing.

## CLI / server

```bash
cortex recall "Alice Acme"              # one query over the three demo documents (no --config)
cp examples/cortex.toml cortex.toml     # a deployment config to start from; see "Deployment config"
cortex check --config cortex.toml --recall "a question"   # validate it, run one query, brain by brain
cortex serve --config cortex.toml       # HTTP: /recall, /mcp, /health, /tools (+ /recall/stream, /metrics if configured)
cortex mcp   --config cortex.toml       # MCP over stdin/stdout, for an agent that launches it
cortex serve                            # no config: the built-in demo brains
cortex token                            # a new bearer token; `cortex token --digest` hashes one read from stdin
cortex bench          # ablation sweep + gate reports, synthetic corpus, stub brains
cortex bench --engines real   # same corpus + queries through real Locus and OMPA
cortex bench --corpus stdlib --engines real   # real text: the standard library's docstrings
cortex analyze events.jsonl   # summarize a telemetry file ([telemetry] jsonl, or JsonLinesTelemetry)
python -m cortex.bench
```

Bench results, stub and real side by side, with what they do and do not show: [`docs/BENCH.md`](docs/BENCH.md).

### Deployment config

A deployment is one TOML file: which brains (Locus, OMPA, another MCP server, your own class), how their origins are trusted, the gate's thresholds and which brains are its cheap tier, per-tenant overrides, the tokens file, telemetry sinks, and how to serve. [`examples/cortex.toml`](examples/cortex.toml) shows every key. The loader is strict on purpose: an unknown key is an error with the nearest valid name suggested (a misspelt `tau_low` that was ignored would change what your queries cost and say nothing), a wrong type or range names the key, nothing is coerced, and no key takes a secret (bearer tokens stay in their own file). The whole file is validated before anything is created, so a wrong file leaves no engine stores, telemetry files or directories behind. Relative paths are relative to the file (the directory the file is in, not the directory of a symlink's target).

What to know before you rely on it:

- **The gate refers to brains by name** (`cheap_tier`, `[gate.authoritative]`). The defaults name the demo brains (`locus`, `kg`, `ompa`). An explicit name that is not a configured brain is an error. But if you name your brains otherwise and set nothing, the defaults match nothing: the gate then asks only your first brain first, and the per-intent shortcuts never apply. `cortex check` prints a warning for each (and so do `cortex serve` and `cortex mcp` when they start). Set `[gate] cheap_tier` and `[gate.authoritative]` to your own names.
- **Engine paths must exist.** An OMPA `vault_path` or a Locus `store_path` that does not exist is an error, because a mistyped path would quietly create an empty store that answers nothing. Set `create = true` to start an empty one on purpose. Locus answers from a store you have already indexed, and the Locus kind does not index for you; OMPA reads the folder.
- **`cortex check` opens the brains** (it must, to smoke-test them), so an engine may create its own index files in an existing vault (OMPA adds a `.palace/` and its folder scaffold). It writes no telemetry and creates no sink files.
- **`kind = "python"`** loads `class = "package.module:Name"`. The class must subclass `cortex.adapters.base.Brain` and implement `search(self, query, limit=5) -> list[Result]` (`Result(id, text, score, origin)`; higher score is better). A module next to the config file is found without setting `PYTHONPATH`. Its `trust` ceiling defaults to **`untrusted`**: a brain returning `notes/a.md` under that ceiling has its results dropped (the router logs `rejected`), so set `trust = "internal"` for first-party content. `args = { ... }` goes to your class as is: paths in it are *not* made relative to the file, and a value there is redacted from error messages but should not be a secret; read secrets from the environment in your class.
- **`[trust]` replaces the built-in policy whole** (first match wins, then `default`); `extend_defaults = true` keeps the built-in rules after yours. The built-in rules: `kg/*`, `people/*`, `notes/*`, `docs/*` internal; `shared/*` shared; `email/*`, `web/*` external; anything else untrusted.
- **The gate reads how many of the query's words the winning hit contains** (`[gate] match_strength`, on by default; for Locus and OMPA, or any brain with `match_strength = "lexical"`). It can only make the gate escalate more, never less: it removed the wrong stops at the default threshold on the real-text bench (the same three off-topic queries, every time), and queries worded unlike your documents now escalate more (stops fell from 37 to 21 of 395 on the natural-language set; appending a couple of off-topic words to a query is enough to stop it stopping). It affects only whether the gate escalates, not how results are ranked. `[gate] match_strength = false` restores the earlier behaviour and measures nothing. Numbers, what was tried and removed, and what they do not show: [`docs/BENCH.md`](docs/BENCH.md), "Match strength".
- **`[gate] enabled = false` does not mean "ask nothing extra"**: with no gate the `fallback` decides, and the default `fanout_all` asks every brain. The same applies to a call with `gate = "off"`.
- **The file is trusted input**: `kind = "python"` imports and runs the class it names, and a config that other users can write to is warned about. What a file cannot describe (a learned gate, a fitted calibrator, a tenant resolver function, a custom authorizer) is built in Python.

- **`kind = "mcp"`** makes another MCP server one of your brains (GBrain's `gbrain serve`, another cortex): cortex starts it (`command = [...]`, no shell, a minimal environment) or reaches it (`url = ...`, TLS verified, no redirects) and calls one tool of it with each query. What it returns is third-party content: trust ceiling `external`, every origin under `origin_prefix`. No key takes a secret: a bearer token is named by `token_env`, and a started server gets variables by name through `env_pass`. `cortex check --recall "..."` starts it and shows what came back. Details, and what was and was not verified (run once against a real GBrain over stdio; not over HTTP): [`docs/INTEGRATIONS.md`](docs/INTEGRATIONS.md), "The other direction".

The server speaks plain HTTP. Put TLS in front of it for anything that leaves the machine (rate limiting and a connection cap are built in: see "Limits and signals"). `cortex serve` refuses to listen beyond a loopback address without a tokens file unless you pass `--no-auth`, with or without `--config`; `cortex check` applies the same refusal and says so. Where the tokens come from, in order: `--tokens-file`, `$CORTEX_TOKENS_FILE`, then `[server] tokens_file`.

## Connect an agent (MCP)

Cortex is an MCP server with one tool, `recall` (and, the other way round, a brain can be another MCP server: see "Deployment config"). `cortex mcp` serves it on stdio for agents that launch a command (Claude Desktop, Claude Code, OpenClaw, Hermes); `POST /mcp` on `cortex serve` serves it over HTTP with the same bearer tokens as `/recall`, and the token decides who is asking. All five protocol revisions through 2026-07-28 are spoken, and recalled text is wrapped so a model can see where each passage came from and how far it is trusted, and so a passage cannot forge that structure. Client snippets, the security model, what is and is not supported, and what was verified: [`docs/INTEGRATIONS.md`](docs/INTEGRATIONS.md).

## Tenants and auth

A call can carry a `principal` (`router.recall(query, principal="acme")`). The cache, telemetry and the authorizer for expensive modes key on it, and each principal can have its own trust policy and gate settings:

```python
from cortex import GateConfig, Router, TenantConfig, TokenAuth, TrustPolicy
from cortex.adapters import KgBrain, LocusBrain, OmpaBrain
from cortex.server import serve

brains = {"locus": LocusBrain(), "ompa": OmpaBrain(), "kg": KgBrain()}   # name -> Brain
acme_rules = {"default": "untrusted",
              "rules": [{"pattern": "notes/*", "tier": "shared"}]}      # origin pattern -> tier

router = Router(brains, tenants={
    "acme":   TenantConfig(trust_policy=TrustPolicy.from_dict(acme_rules)),
    "globex": TenantConfig(gate=GateConfig(tau_low=0.4)),
})
# make tokens with `cortex token`; 16+ printable ASCII characters, no spaces
serve(router, auth=TokenAuth({"acme": "acme-token-0123456789abcdef",
                              "globex": "globex-token-0123456789abcdef",
                              "ops": "ops-token-0123456789abcdef"}, admins=["ops"]))
```

The same thing as a config file is `[tenants.acme.trust]` and `[tenants.globex.gate]` in `examples/cortex.toml`.

### Tenants

- **A tenant inherits what it does not set.** A principal with no entry, and a call with no principal, use the router's own policy and gate. `Router(..., strict_tenants=True)` refuses them instead, which is what you want when every caller should have an entry: a typo in a principal name then fails loudly.
- **In Python, `gate=GateConfig(...)` gives the tenant a rule gate with exactly those settings**, not an overlay on the router's: set every field the tenant needs. **In a config file it is the other way round**: `[tenants.acme.gate] tau_low = 0.9` overlays the router's `[gate]` key by key, so the tenant keeps the router's `cheap_tier` and the rest. (A tenant's `[tenants.x.trust]` replaces the router's policy whole in both.) If the router uses a learned gate, a tenant with its own `GateConfig` does not get it; pass a gate object instead. Two tenants given the same gate object share its learned state.
- **The router's own gate is the master switch.** Switched off or suspended, it is off for every tenant, whatever their own settings.
- **This is not data isolation.** Every tenant searches the same brains. Tenants differ in how results are classified and in how the gate spends calls.
- If a tenant's configuration cannot be loaded, the recall is refused rather than run under the router's defaults, which may be more permissive.
- **Under `strict_tenants`, a principal with no tenant entry gets an error, not a friendly message**: `500 {"error": "internal error", "type": "TenantConfigError"}` over `/recall`, and `-32603 Internal error` over MCP (the reason is in the server log). That includes the principal a stdio server runs as (`--principal`), which needs its own `[tenants.<name>]` entry. `cortex serve` and `cortex check` warn about tokens whose principal has no tenant entry, and about tenant entries no token maps to.
- The authorizer for expensive modes is separate and still permissive by default: with auth on, every tenant may ask for `gate="force_fanout"` or `gate="off"`, or for `accuracy_hint="high"`, unless you pass `authorizer=principal_allowlist({...})` or `deny_force_modes` (in a config file, `[router] allow_force_modes = ["ops"]`; an empty list means no one).

### Auth

- **With `auth`, the token decides the principal.** Every endpoint except `/health` needs `Authorization: Bearer <token>`. A request body that names a different principal is refused (403). `/metrics`, which shows every tenant's traffic, needs an admin principal. `POST /mcp` takes the same token; the MCP tool has no `principal` argument at all.
- **Without `auth`, anyone who can reach the server can call it, including a web page in a browser on the same machine.** (`/mcp` refuses requests that look like a web page's, see [`docs/INTEGRATIONS.md`](docs/INTEGRATIONS.md); the older endpoints do not, so use a tokens file even on localhost if you run a browser.) `/recall` runs with no principal. `/recall/stream` takes the principal from the request body, as it always has, so any caller can claim any principal there. The server warns at startup if the router has tenants or an authorizer that this would undermine.
- **Tokens** are printable ASCII with no whitespace, at least 16 characters; `cortex token` makes one (`cortex.auth.new_token()` in Python). They are kept as SHA-256 digests and compared in constant time. The mapping is principal to token; error messages never print either side.
- **A tokens file** for `cortex serve --tokens-file` (or `$CORTEX_TOKENS_FILE`, or `[server] tokens_file`) looks like `{"tokens": {"acme": "<token>", "ops": "<token>"}, "admins": ["ops"]}`. A value can be a list of tokens, or a digest (`echo TOKEN | cortex token --digest`, or `cortex.auth.token_digest()`: `"sha256:..."`) so the file is not itself a credential. Loading a file that holds tokens in clear and is readable by other users warns, and so does one that every user can write to (anyone who can write it can add a token).
- **A tokens file is followed, so rotating or revoking a token needs no restart.** `cortex serve` checks it every second (`[server] tokens_reload_s`, `--tokens-reload-s`; 0 reads it once) by reading it and comparing a hash, on a thread of its own, so no request does file I/O and an edit that keeps the size and modification time is still seen. To rotate: give the principal both tokens, move the client, then drop the old one. To revoke: remove the token. The next request with it is 401 (a request already running, or an open `/recall/stream`, is not cut). **A file that cannot be read (a deleted one included), does not parse, or holds no token is ignored, and the tokens in force are the last good ones: a typo made while revoking a leaked token leaves it valid.** Each applied file is logged as a warning (so it shows without any logging set up), a bad one is logged as an error at once and every minute after, and with `[telemetry] metrics = true` both are counted (`cortex_tokens_reload_total{result="ok"|"error"}`, the error once per distinct bad file, and a counter does not exist until its first event) and `cortex_tokens_file_stale` is 1 while a bad file lasts (readable by an admin only, so revoking the last admin blinds it: alert on it being 1 for more than a minute); check a file first with `cortex check --config ... --tokens-file new.json`, and replace it atomically (write a new file beside it and rename it over). `[server] tokens_max_stale_s` (off by default) turns that round after a time: once the file has been unusable that long, every token is refused until it is fixed, which bounds how long a token revoked in a broken edit stays valid and makes a broken or deleted file an outage, for the admin too. A file that keeps changing and never reads the same twice counts towards the limit as well. `cortex_tokens_fail_closed` is 1 while it lasts, but `/metrics` needs the admin's token, which is refused then: alert on the scrape failing with 401 (the log line and `cortex_tokens_reload_total{result="closed"}` after recovery say what happened). The limit is never shorter than `tokens_reload_s`. Emptying the file cannot revoke everything (it is refused like any file with no token); to lock every caller out, install a file holding one digest nobody has the token for (`{"tokens": {"locked-out": "$(cortex token | cortex token --digest)"}}`), or stop the process. Admins that the new file no longer gives a token are dropped with a warning so the rest of the edit applies (`cortex check` is stricter: it refuses such a file). **Only the tokens are followed**: the `[tenants]` entries are read once, so a principal added by a reload has no entry until a restart (the log says so; under `strict_tenants` every request from it fails with a 500). Whoever can write the file can mint a token within a second: keep it `0600` and owned by the server's user.
- The server warns at startup about principals that have a token but no tenant entry, and tenant entries no token maps to.

### Limits and signals

- A request body of at most 1 MiB, a query of at most 8192 characters, `limit` from 1 to 100. Malformed requests get 400, oversized ones 413. `null` for an optional field means "not given", and `deadline_ms: 0` means no deadline.
- Each connection has its own thread, so a slow client holds up only itself. The 30 second socket timeout is an idle timeout: a client that goes quiet is dropped, one that trickles bytes is not. Token guessing is not slowed (use the long random tokens `cortex token` makes).
- **Connections are capped** (`[server] max_connections`, default 256, `--max-connections`; 0 means no cap, which is also what a server built in code does unless given `limits`). A connection counts from accept until its socket is closed, so a slot cannot leak. When the server is full, a new connection takes the place of the oldest one that is still *sending its request* (older than a second), because that is what a slow or silent attacker holds open; only when there is none does the newcomer get `503` with `Retry-After: 1`. A request that takes more than 20 seconds to arrive (the 30 second socket timeout is per read, so a byte at a time never trips it) is cut. **`max_connections = 0` turns all of this off, the deadline and the connection metrics included.** A connection that is being served is never cut: a flood of valid callers is what the rate limit answers. A liveness probe over HTTP, or a `/metrics` scrape, is refused like any other connection while the server is full, which is when you most want the metrics: probe the TCP port (or `/health` with a retry) rather than restarting on one `503`, and expect a gap in the scrape. Running out of file descriptors no longer spins the accept loop; `cortex check` warns when the cap is near the process's open-file limit (keep a margin: connections that have just been cut are still closing, so for a moment there can be a few more sockets than the cap). `cortex_connection_events_total{event=refused|evicted|deadline|accept_error}` and `cortex_connections_open` show it.
- **Upgrading:** `cortex serve` now caps connections at 256, cuts a request that takes over 20 seconds to arrive, and follows the tokens file every second. `[server] max_connections = 0` and `tokens_reload_s = 0` give the old behaviour back; a server built in code (`serve()`, `CortexServer`, `TokenAuth.from_file`) is unchanged unless it is given `limits` or `reload_s`.
- **Recalls can be rate limited** (`[server] rate_limit_per_s` and `rate_limit_burst`, `--rate-limit-per-s`; off by default). A token bucket per caller: the principal, or with no tokens the client's address (an IPv6 address counts as its /64). Behind a reverse proxy every client has the proxy's address and shares one allowance, so use tokens, or limit at the proxy; `X-Forwarded-For` is never trusted, because anyone can write it. It is charged for `/recall`, `/recall/stream` and each `tools/call` of `/mcp` (a batch pays its size, at most 16, and may leave the caller in debt, so it is served once and the next call waits; a request that is refused after being charged, such as a malformed body or a batch that is too large, has still used its allowance, but never more than 16), not for the MCP handshake, `/health`, `/tools` or `/metrics`. Over it: `429` with `Retry-After` (a JSON-RPC error with code -32000 over `/mcp`), counted by principal in `cortex_rate_limited_total`, logged once per caller per ten seconds. The table that holds the callers is bounded (twice the number of principals with a token, at least 10,000); `cortex_rate_limit_active_evictions` counts callers whose allowance was forgotten before it had refilled, which means the limit is being bypassed for them (more addresses than the table holds, with no tokens): above zero, use tokens or limit at the proxy. It does not slow a flood of bad tokens (a `401` costs nothing). **`[server] max_inflight_per_caller`** (`--max-inflight-per-caller`; off by default) limits how many recalls one caller may have *running* at once (`/recall`, `/recall/stream` and `/mcp` share the places), so a tenant with slow recalls cannot hold every connection and starve the others; over it, `429` with `Retry-After: 1`, counted in `cortex_concurrency_limited_total`. **One principal can have limits of its own** (`[server.callers.<principal>]` with `rate_limit_per_s`, `rate_limit_burst`, `max_inflight_per_caller`; a key left out is the server's, and `0` means no limit for that caller, so a monitoring tool is not refused by the limit it watches); `cortex check` warns about a name that has no token.
- The router runs at most `max_workers` brain calls at once across all requests (`Router(..., max_workers=...)`; by default 32, or four per brain if that is more). Calls beyond that queue, and time spent queueing counts against the per-brain timeout.
- Request bodies may be framed by `Content-Length` or `Transfer-Encoding: chunked` (a client that streams its body); a request that is framed both ways, with another encoding, or with a `Content-Length` that is not plain digits is refused (400). The server speaks HTTP/1.0: every response closes its connection.
- **Progress over MCP** (`[mcp] progress`, on by default): a tool call that carries a progress token is told once when the first stores have answered and more are being asked, then gets its result; counts only, never text from a store. Over HTTP that answer is an event stream for a client that accepts one. The first answer is not delivered early. Details: [`docs/INTEGRATIONS.md`](docs/INTEGRATIONS.md).
- At most 64 `/mcp` requests are in progress at once; the next gets `503` with `Retry-After`. Over stdio the limit is 256 waiting calls, past which a call is answered "server busy" (`-32000`).
- Responses are JSON `{"error": "..."}` on failure, including the server's own refusals (unsupported method, malformed request line); a 500 adds the exception type and nothing else. The details go to the `cortex.server` logger, as do rejections (never the token).
- With a Prometheus sink configured, `cortex_http_responses_total{route, code}` counts every response, including the ones the router never saw.

## Architecture (short)

`recall()` → classify intent → **cost-benefit gate** picks a plan → fan out across brains in parallel → **RRF fuse** → escalate to **lineage-aware competence-weighted consensus** when confidence is low.

### When the gate escalates

After the first tier answers, the gate reads one number in [0, 1] (`Response.gate_signal`, from `cortex.router.evidence`): how far the best result is ahead of its runner-up in the answering brain's own scores, scaled by how competent that brain is for this kind of query and, for a brain that matches words, by the share of the query's words the best result contains. `GateConfig` holds the two thresholds:

| signal | what happens |
|---|---|
| below `tau_low` (default 0.6) | escalate: call the remaining brains and cross-reference |
| between `tau_low` and `tau_high` (default 1.0) | escalate only with `accuracy_hint="high"` |
| at or above `tau_high` | never escalate |

With the defaults:

- The gate stops at the first tier only for a clear winner, or a brain's only match, from a brain whose competence for the intent is at least 0.6 (and, for a brain that matches words, whose best result contains most of what was asked for).
- `accuracy_hint="high"` escalates unless the answering brain declares competence 1.0 for the intent.

At any threshold above zero the gate escalates when the first tier must not be accepted on its own:

- a first-tier brain's best result is not first-party content: a trust tier less trusted than `internal`, which includes any origin the trust policy does not know;
- a first-tier brain failed;
- the first tier's results contradict each other across sources.

`tau_low` is not tuned to any traffic. `cortex bench` prints what each threshold would have done (stops, wrong stops, missed and wasted escalations); [`docs/BENCH.md`](docs/BENCH.md) has the current numbers. The gate can be switched off (`GateConfig(enabled=False)`), suspended (`suspend_until`), or turned off for one call (`gate="off"`).

## Layout

```
pyproject.toml
ROADMAP.md          # what has been built, by area
docs/NEXT.md        # forward MVP
docs/INTEGRATIONS.md  # connecting agents over MCP
examples/cortex.toml  # a deployment config, every key shown
src/cortex/
  adapters/         # locus, ompa, kg, external, locus_engine, ompa_engine; mcp_brain + mcp_client (consult another MCP server)
  router/           # config, gate, evidence (the gate's signal), router
  fusion/           # rrf, consensus, support (how a hit supports an origin)
  classify/         # intent
  learn/            # bandit, gate
  bench/            # corpora (synthetic, stdlib_docs) + metrics + ablation + gate audit; real.py = Locus/OMPA profile
  interfaces/       # mcp_protocol (the protocol), mcp_stdio, mcp_http; mcp_server = the JSON handler
  config.py         # the deployment config file -> a ready Router, auth, sinks
  validation.py     # request validation shared by /recall and the MCP tool
  auth.py           # bearer tokens -> principals, for the HTTP server
  tenants.py        # per-tenant trust policy and gate settings
tests/              # 2056 tests
```

## License and credits

Apache License 2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Cortex integrates with, and does not copy, the projects it names (Locus, OMPA, Pliamem; OpenClaw, GBrain and Hermes as integration targets). They keep their own licenses.
