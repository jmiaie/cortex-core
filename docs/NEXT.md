# Cortex — next MVP steps

Everything in [`ROADMAP.md`](../ROADMAP.md) is built (security, bench, accuracy, cache/deadlines, telemetry, learned gate, adapters, streaming, Prometheus, replay, multi-tenant, MCP, deployment config). This file is the **forward** list.

## Status (2026-11-22)

| Item | State |
|---|---|
| Core suite | **2056** passed with Locus, OMPA and the MCP SDK installed (plus one expected failure: a live IPv6 test where there is no IPv6 loopback); **1952** passed, 15 skipped with none of them |
| Runtime deps | None (stdlib only) |
| Optional brains | `cortex[locus]`, `cortex[ompa]` (`jmiaie/locus`, `jmiaie/ompa`) |
| CI | `.github/workflows/ci.yml`: ruff + pytest on Python 3.11–3.13 (with the test-only MCP SDK), plus a `real-engines` job with Locus + OMPA + the SDK at pinned commits (zero skips, both bench tables) |
| Bench | Synthetic and real-text corpora, stub and real engines, gate reports: [`BENCH.md`](BENCH.md) |

## Next MVP (pick in order)

### 1. Wire real brains in a demo profile

Local path slice (2026-10-02):

- `requirements-local-brains.txt` path-installs sibling clones of `jmiaie/locus` (distribution **`locus-rag`**, not the unrelated PyPI project `locus`) and `jmiaie/ompa`.
- `cortex[locus]` depends on `locus-rag`. `pip install -e ".[dev,locus,ompa]"` still works when that distribution is on the index; the requirements file is the local-clone path.
- Real-engine tests skip when the import fails. Origin mapping is also covered without the engines, by fake-engine tests in `tests/test_origin_mapping.py`.
- `examples/demo_recall.py` shows gate → RRF → consensus on `LocusEngineBrain` + `OmpaEngineBrain`.

Real engines in the bench (2026-11-22): `cortex bench --engines real`; see [`BENCH.md`](BENCH.md). What it showed, and what follows from it:

- Locus and OMPA (keyword mode) find the same relevant files on the synthetic corpus, so no routing config changes accuracy there. A real-text corpus now ships with the bench (`cortex bench --corpus stdlib`: the standard library's docstrings); on it the two engines differ a little and escalation improves 12 answers in 489. A proper test of routing still needs engines that disagree more (OMPA semantic mode, Locus hybrid with KG triples).
- **Fixed: the escalation signal.** It was a margin over rank-only RRF scores, constant at 0.0164 for any first tier with two or more results. `cortex.router.evidence` now derives it from each brain's own score curve: the margin between the best-supported origin and its runner-up, scaled by the brain's competence for the intent, and set to zero when the first tier must not be accepted alone (outsider content at the top, a failed first-tier brain, or results that contradict each other). On real text it ranks right first-tier answers above wrong ones with AUC 0.83, against 0.57 before. `Response.gate_signal` (and the telemetry field of the same name) keeps the value even when escalation replaces the results. Detail and measurements: [`BENCH.md`](BENCH.md), "The gate's escalate-or-stop decision".
- **Open, owner's call: the default `tau_low`.** It is 0.6, the gate's existing bar for trusting one brain alone. On the real-text bench 0.4 skips 117 more escalations of 489 and misses none, but that rests on 12 queries where escalation helps. Decide after a run on a corpus closer to the real vault; `cortex bench` prints the table to decide from.
- **Fixed for brains that match words: the signal could not see how strong a match is.** A document that merely shared a word with an off-topic query could be the brain's only match, or far outscore the rest, and then got the brain's full competence; the wrong stops on the real-text bench were like this (the same three off-topic queries every time; no answerable query stopped wrongly). `Result.strength` (the share of the query's terms a hit contains, reported by a brain or measured by the router for brains that declare `match_strength = "lexical"`; the real engines do) now scales the gate's margin by the *winner's* strength. It affects the gate only: ranking escalated results by it was built, measured on 12,500 queries by an independent review, and removed (worse on queries with one rare word and generic ones, sign-unstable across the text unit an engine returns, and a way for a stuffed page to rank first). Queries worded unlike the documents now escalate more (stops 37 → 21 on the natural set), and a caller who appends off-topic words can force escalation. Still open: strength that weights terms by rarity (needs engine statistics: BM25 term coverage from the engines themselves), engines that match meaning, a language-aware tokeniser. [`BENCH.md`](BENCH.md), "Match strength", has the numbers, the cost, and what they do not establish.
- **Open: dense engines.** Scores in a narrow band give small margins, so a semantic first tier would escalate almost always. Untested: OMPA's semantic index was not installed. Likely needs a per-brain score floor.
- **Fixed: confidence and ranking after escalation.** `consensus` scored origins only by which brains found them: origins found by the same brains tied, kept the first brain's order, and reported exactly 0.5. It now ranks by support (how each brain scored the origin, times its competence, merged by lineage) and reports the margin over the runner-up, bounded for lists cut off at the limit and zero when another source contradicts the top result. On real text the confidence's AUC went from 0.57 to 0.84. The top result is right as often as before (412 of 489 against 413), though 6 top results changed. [`BENCH.md`](BENCH.md), "Confidence and ranking after escalation".
- **Done: agreement within a lineage counts.** Consensus kept only the best support among brains of one lineage, so the top result was always the more competent engine's own top hit. An origin now gets the best support plus half the mean of what the lineage's other brains give it. On a hold-out of 8,565 queries the top result is right about 2 more times per 100 (249 better, 87 worse); it costs a document only one engine finds. The mean over the lineage looked better on our own sets and its confidence gain did not survive the hold-out, so it was not shipped. [`BENCH.md`](BENCH.md), "Agreement within a lineage". Events are schema version 4.
- **Fixed for brains that match words: a brain's only hit got its full competence however weak the match,** in ranking too (see above).
- **Changed behaviour to know about.** Thresholds set for the old signal mean something else now and should be revisited. `raw_confidence` is a support margin in [0, 1] on both paths; after escalation it used to be between 0.5 and 1.0, and it is now 0 for a tie, so a calibrator fitted or a bandit policy trained on earlier telemetry is stale. Events carry `schema_version` (2 from that change, 3 with match strength, 4 with agreement within a lineage; absent means 1) so old and new rows can be told apart: do not fit, train or replay across versions. Version 3's `gate_signal` is the margin scaled by the winner's strength (`gate_evidence.top_strength`), so it is lower than version 2's for the same answers when strength is measured; `[gate] match_strength = false` gives version 2's values. With `limit=1` the gate always escalates and the answer reports zero confidence. Hits scored zero or below rank last after escalation, so a brain that reports distances must convert them. Origins that match no trust rule are never trusted alone. A failed first-tier brain always escalates.
- **Bench metrics need a second pass before they carry claims.** "P@5" divides by results returned rather than by 5, and on the synthetic corpus R@5 is at its ceiling for three of four intents. See `BENCH.md`.

Still open: item 2 (learned gate on real traffic), which needs real traffic.

### 2. Persist + tune the learned gate on real traffic

- Run a server (`cortex serve --config` with `[telemetry] sqlite = ...` gives the telemetry; `PersistentLearnedGate` still needs a Python script) with `SqliteTelemetry` + `PersistentLearnedGate`.
- Collect a week of hashed-query telemetry; `cortex.replay` against an alternate calibrator/gate.
- Success: measurable plan-change rate and latency delta vs the rule gate — not just bench synthetic.

### 3. Hardening for a deploy

- Done: bearer-token auth on the HTTP server (`cortex.auth`, `serve(..., auth=...)`, `cortex serve --tokens-file`). The token decides the principal; a body that names another is refused; `/metrics` needs an admin principal.
- Done: per-tenant trust policy and gate configuration (`cortex.tenants`, `Router(..., tenants=..., strict_tenants=...)`). The router's own gate stays the master switch.
- Done: request validation (400 for malformed fields, 413 for bodies over 1 MiB), one thread per connection with a socket timeout, error responses that do not carry exception text, rejections and failures logged and counted.
- Done: startup warnings for configurations that undermine themselves (tenants or an authorizer without auth, tokens and tenant entries that do not line up), and `cortex serve` refusing to listen beyond localhost without auth.
- Done (deploy hardening): a cap on connections, with room made by cutting a connection still sending its request, and a rate limit per caller (`cortex.limits`, `[server] max_connections`, `rate_limit_per_s`). Still needed in front of it: TLS. The server speaks plain HTTP and has no lockout of bad tokens.
- Done: `[server] max_inflight_per_caller` (off by default) bounds how many recalls one caller has running, so a tenant cannot hold every connection slot. Open: there is no per-address cap on connections (wrong behind a proxy); when the server is full the connection cut is the oldest of the address holding the most, which a botnet of many addresses defeats.

- Open: tenants share the same brains. Data isolation needs per-tenant brain sets or brains that take the principal.
- Done: `cortex serve --config` / `cortex mcp --config` run a real deployment from a TOML file (brains, trust, gate, tenants, tokens file, telemetry, metrics); see `examples/cortex.toml`. A learned gate, a fitted calibrator, a tenant resolver and a custom authorizer are still built in Python.
- Done (deploy hardening): a tokens file is followed (`[server] tokens_reload_s`): rotation and revocation need no restart. A file that does not parse is ignored with the last good tokens kept (logged each minute, counted, `cortex_tokens_file_stale`), so a typo while revoking leaves the token valid; `[server] tokens_max_stale_s` (off by default) fails closed after a time. A tenant gained by a reload with no `[tenants]` entry is logged, not refused. Tokens given through the library as a mapping are still fixed.
- Open: document env/config for allowlists (`ExternalBrain`) and sanitize-on-by-default for LLM-facing outputs.
- Open: process-isolate hung brains (see "Known gaps").

### 4. CI

- Done: `.github/workflows/ci.yml` runs `ruff check .` and, on Python 3.11/3.12/3.13, `pip install -e ".[dev,conformance]"` + `pytest -q`. `conformance` is the official MCP SDK, a test-only extra: nothing in cortex imports it, and its tests skip without it.
- Done: `real-engines` job installs Locus and OMPA from their repos at pinned commits, fails on any skipped test, and prints both bench tables. Kept separate so the core jobs stay dependency-free.

## Known gaps

Carried over from the extraction handoff, plus what the work since has found. None is caught by a test.

- **A brain that times out keeps its thread.** The router stops waiting but cannot kill the thread, so a backend that hangs forever leaks workers. An asyncio-native router would fix this, and so would process isolation. Not started: streaming already works over threads, and no consumer needs native async yet.
- **Smaller transport limits, found by review and left as they are.** A log call blocks if stderr is an undrained pipe; `cortex mcp` whose client closes stdout but leaves stdin open and silent does not notice until the next line or end of input; HTTP is 1.0 only (no keep-alive); `POST /mcp?x=1` and `/mcp/` are 404 (exact path match). None needs a consumer's attention yet.
- **Conflict detection is a handful of regexes** (`works_at`, `founded`, `is_a`, `invested_in`). It is a placeholder for real claim extraction, and it has false positives.
- **The default calibrator constants are untuned placeholders.**

## MCP and integrations: what is left

Done: a real MCP server (stdio and HTTP) for `recall`, checked against the official SDK's client, and the OpenClaw question answered (see [`INTEGRATIONS.md`](INTEGRATIONS.md): the old manifest was invalid and a Python project cannot be a native OpenClaw plugin, so it is configured as an MCP server).

- **Not run against OpenClaw, Hermes, Claude Desktop or Claude Code themselves.** Their configuration snippets come from their documentation. The first person to try one should say if it fails.
- **Progress over MCP is served; the first answer is still not delivered early.** A `tools/call` with a progress token is told once when the first stores have answered and more are being asked (stdio: a notification line; HTTP: an event stream that starts only with that first event), then gets its result. An MCP tool call has one result and a model does not read progress messages, so the two-phase answer stays a `/recall/stream` feature. Not served: resumable streams (`Last-Event-ID`), `GET /mcp`, keep-alive pings (a proxy that cuts idle streams after less than a slow recall takes will cut them), and, in the 2026-07-28 revision, treating a closed stream as a cancellation (the recall runs to its end).
- **Static bearer tokens, not OAuth 2.1.** Fine for a deployment you control; a client that insists on OAuth discovery will not work. Add it only if a client needs it.
- **Cortex as an MCP *client*: built, and run once against a real GBrain.** `kind = "mcp"` / `cortex.adapters.McpBrain` calls one tool of another MCP server over stdio (a started process) or HTTP, reads the passages out of the answer and treats them as external content (see [`INTEGRATIONS.md`](INTEGRATIONS.md), "The other direction"). It was tested against scripted servers, a real cortex and the official SDK's servers; for GBrain 0.60.761.0 over stdio on a small keyword-only brain it works (recorded in `tests/fixtures/gbrain_recorded.json`, replayed by `tests/test_gbrain_contract.py`, redone live by the opt-in `tests/test_gbrain_live.py`). Not covered: GBrain over HTTP (OAuth), an embedding-enabled or large brain, later versions. Left: a loop (cortex consulting a cortex that consults it) is stopped only by timeouts; no resource or prompt use; no resuming a broken event stream, no proxy support, no OAuth for a remote that needs it (a static bearer token only); a token is read once; one query string only; a remote's ranking without scores is lost. `ExternalBrain` remains a stub base for services that speak something other than MCP.
- **A Hermes memory-provider plugin** (Hermes is Python, and has a plugin route for memory providers) and a **native OpenClaw plugin** (TypeScript, only for what an MCP server cannot do: memory or context-engine slots, prompt hooks) are possible and not started. Neither is needed for `recall` to work.
- **MCP prompts and resources** are not served. `recall` is the only capability.

## Explicitly later

- Multi-tenant SaaS packaging, Redis cache backend, cryptographic origin signing (ROADMAP #2 follow-on).

## Non-goals

- Vendoring OpenClaw / GBrain / Hermes (integrate through their documented interfaces only: MCP configuration, adapters).
