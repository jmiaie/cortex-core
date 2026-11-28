"""Cortex router: classify -> gate -> fan out -> fuse -> (escalate -> cross-reference).

Fan-out isolates per-brain failures and enforces a per-brain timeout, so one
slow or broken backend degrades gracefully instead of failing or hanging the
query. Each result is annotated with a trust tier and (optionally) rendered for
safe LLM consumption; brains may not surface results stricter than their own
trust ceiling. Expensive overrides (`force_fanout`, `accuracy_hint="high"`) are
gated by an optional authorizer.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field, replace
from time import perf_counter, time as wall_time
from typing import Callable, Optional

from ..adapters.base import Brain, Result, derive
from ..authz import Authorizer, UnauthorizedMode, allow_all
from ..cache import TTLCache, normalize_query
from ..calibration import Calibrator, IdentityCalibrator
from ..classify.intent import classify
from ..fusion.consensus import Consensus, contradicts, cross_reference, detect_conflicts
from ..fusion.rrf import rrf
from ..fusion.strength import coverage, query_terms
from ..sanitize import render
from ..telemetry import (EVENT_SCHEMA_VERSION, NullTelemetry, Telemetry,
                         query_fingerprint)
from ..tenants import TenantConfig, TenantConfigError, Tenants
from ..trust import DEFAULT_POLICY, Trust, TrustPolicy
from .config import GateConfig
from .evidence import NO_EVIDENCE, Evidence, TierResult, assess, contradicted
from .gate import Gate, Plan


@dataclass
class BrainCall:
    brain: str
    status: str  # ok | empty | error | timeout | rejected | cached
    count: int
    latency_ms: float
    error: Optional[str] = None
    results: list[Result] = field(default_factory=list)
    rejected: int = 0  # results dropped for trust-ceiling violation
    cached: bool = False


@dataclass
class Response:
    query: str
    intent: str
    results: list[Result]
    confidence: float        # calibrated; treat as probability iff calibrator was fit
    plan: Plan
    brains_called: list[str]
    latency_ms: float
    # Pre-calibration confidence in the returned results: the first-tier
    # signal when no cross-reference ran, the consensus confidence when it did.
    raw_confidence: float = 0.0
    # The first-tier signal the gate decided on. Unlike raw_confidence it is
    # kept when escalation replaces the results, so gate decisions can be
    # tuned from telemetry. `gate_evidence` is its breakdown.
    gate_signal: float = 0.0
    gate_evidence: dict = field(default_factory=dict)
    # The result limit the caller asked for. The gate signal depends on
    # whether a brain filled it, so a faithful replay needs it.
    limit: Optional[int] = None
    brain_outcomes: list[dict] = field(default_factory=list)
    corroboration: dict = field(default_factory=dict)
    conflicts: list = field(default_factory=list)
    escalated: bool = False
    injection_detected: list[dict] = field(default_factory=list)
    phase: str = "final"  # "initial" (cheap tier) | "upgraded" | "final"
    principal: Optional[str] = None  # set when recall was invoked with a principal


@dataclass(frozen=True)
class _Scope:
    """What one recall runs under: who is asking, and the trust policy and
    gate that apply to them."""
    principal: Optional[str]
    trust_policy: TrustPolicy
    gate: Gate


@dataclass
class StreamingResponse:
    """Two-phase result: `initial` returns synchronously from the cheap tier;
    `upgrade` is a Future that resolves to the cross-referenced response when
    escalation completes in the background, or None when no escalation runs."""
    initial: Response
    upgrade: Optional[Future] = None


class Router:
    def __init__(self, brains: dict[str, Brain], gate: Gate | None = None,
                 timeout_s: float = 5.0, telemetry: Telemetry | None = None,
                 log_queries: bool = False,
                 trust_policy: TrustPolicy | None = None,
                 authorizer: Authorizer | None = None,
                 sanitize_output: bool = False,
                 calibrator: Calibrator | None = None,
                 cache: TTLCache | None = None,
                 tenants: Tenants | None = None,
                 strict_tenants: bool = False,
                 max_workers: int | None = None):
        self.brains = brains
        self.timeout_s = timeout_s
        self.telemetry = telemetry or NullTelemetry()
        self.log_queries = log_queries
        self.trust_policy = trust_policy or DEFAULT_POLICY
        self.authorizer = authorizer or allow_all
        self.sanitize_output = sanitize_output
        self.calibrator = calibrator or IdentityCalibrator()
        self.cache = cache
        self.lineage_of = {n: (b.lineage or "") for n, b in brains.items()}
        self._competence = {name: dict(b.competence) for name, b in brains.items()}
        self.gate = gate or Gate(GateConfig(), self._competence)
        # Per-tenant overrides of the two above; see `cortex.tenants`.
        if tenants is not None and not callable(tenants):
            for name, config in tenants.items():
                if not isinstance(config, TenantConfig):
                    raise TypeError(f"tenants[{name!r}] must be a TenantConfig")
            tenants = dict(tenants)
        self._tenants = tenants
        # With strict_tenants, a principal that has no tenant entry (a typo, a
        # token issued before its tenant was configured, or no principal at
        # all) is refused instead of being served under the router's own
        # policy and gate.
        if strict_tenants and tenants is None:
            raise ValueError("strict_tenants=True needs tenants: with none configured "
                             "every recall would be refused")
        self._strict_tenants = strict_tenants
        # Persistent pool: avoids per-call churn, and lets a timed-out brain's
        # thread drain in the background without blocking pool teardown.
        # `max_workers` bounds how many brain calls run at once across all
        # concurrent recalls; calls beyond it queue, and time spent queueing
        # counts against the per-brain timeout.
        workers = max_workers or max(32, len(brains) * 4)
        self._pool = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="cortex-brain"
        )
        # Background upgrades get a pool of their own. An upgrade waits on
        # brain calls; run on the brain pool, enough concurrent upgrades fill
        # every worker with tasks waiting for workers, and every brain call in
        # the router times out.
        self._upgrade_pool = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="cortex-upgrade"
        )

    def recall(self, query: str, limit: int = 5, gate: str = "auto",
               accuracy_hint: str | None = None,
               principal: Optional[str] = None,
               deadline_ms: float | None = None,
               on_progress: Callable[[dict], None] | None = None) -> Response:
        """`on_progress`, if given, is told once when the first tier is in
        and more stores are about to be asked: `{"stage": "escalating",
        "results": <passages so far>, "more_stores": <how many more>}`. It runs
        on this thread before those stores are asked, so it must not block
        (its time counts against the deadline); whatever it raises is dropped."""
        self._authorize(principal, gate, accuracy_hint)

        start = perf_counter()
        deadline_at = (start + deadline_ms / 1000.0) if deadline_ms else None
        # Inside the clock: a tenant resolver's time counts towards the
        # latency reported and the deadline.
        scope = self._scope(principal)
        intent = classify(query)
        available = list(self.brains)
        plan = scope.gate.plan(intent, available, override=gate)

        calls = self._fan_out(plan.brains, query, limit, deadline_at, scope)
        fused = rrf([c.results for c in calls if c.results])
        evidence, conflicts, escalate_now = self._gate_decision(
            scope, gate, plan, calls, intent, limit, accuracy_hint)
        raw_confidence = evidence.confidence

        budget_left = deadline_at is None or perf_counter() < deadline_at
        do_cross = (plan.cross_reference or escalate_now) and budget_left
        escalated = escalate_now and not plan.cross_reference and budget_left

        corroboration: dict = {}
        if do_cross:
            extra = [b for b in available if b not in plan.brains]
            if extra:
                if on_progress is not None:
                    try:
                        # `count` is what this caller may see (after its trust
                        # policy); what was dropped is not said.
                        on_progress({"stage": "escalating",
                                     "results": sum(c.count for c in calls),
                                     "more_stores": len(extra)})
                    except Exception:
                        pass
                calls += self._fan_out(extra, query, limit, deadline_at, scope)
            cons: Consensus = cross_reference(
                [c.results for c in calls if c.results], intent,
                scope.gate.competence, lineage_of=self.lineage_of,
                cut_off=_cut_off(calls, limit),
            )
            fused = cons.results
            raw_confidence = cons.confidence
            corroboration = cons.corroboration
            conflicts = cons.conflicts
        confidence = self.calibrator.transform(raw_confidence)
        resp = self._build_response(
            query=query, intent=intent, plan=plan, calls=calls, fused=fused,
            limit=limit, confidence=confidence, raw_confidence=raw_confidence,
            corroboration=corroboration, conflicts=conflicts,
            escalated=escalated, start=start, phase="final",
            principal=principal, evidence=evidence,
        )
        self._emit(resp)
        return resp

    def recall_streaming(self, query: str, limit: int = 5, gate: str = "auto",
                         accuracy_hint: str | None = None,
                         principal: Optional[str] = None,
                         deadline_ms: float | None = None,
                         on_upgrade: Callable[[Response], None] | None = None,
                         ) -> "StreamingResponse":
        """Return the cheap-tier answer synchronously; if escalation would
        improve the result, run cross-reference in the background and resolve
        the upgrade future when it lands. Optional `on_upgrade(response)` is
        invoked from the background worker; callback failures are swallowed
        so they cannot break the engine."""
        self._authorize(principal, gate, accuracy_hint)

        start = perf_counter()
        deadline_at = (start + deadline_ms / 1000.0) if deadline_ms else None
        scope = self._scope(principal)
        intent = classify(query)
        available = list(self.brains)
        plan = scope.gate.plan(intent, available, override=gate)

        calls = self._fan_out(plan.brains, query, limit, deadline_at, scope)
        fused = rrf([c.results for c in calls if c.results])
        evidence, conflicts, escalate_now = self._gate_decision(
            scope, gate, plan, calls, intent, limit, accuracy_hint)
        raw_confidence = evidence.confidence
        initial_confidence = self.calibrator.transform(raw_confidence)

        initial = self._build_response(
            query=query, intent=intent, plan=plan, calls=calls, fused=fused,
            limit=limit, confidence=initial_confidence, raw_confidence=raw_confidence,
            corroboration={}, conflicts=conflicts, escalated=False, start=start,
            phase="initial", principal=principal, evidence=evidence,
        )
        self._emit(initial)

        budget_left = deadline_at is None or perf_counter() < deadline_at
        if not ((plan.cross_reference or escalate_now) and budget_left):
            return StreamingResponse(initial=initial, upgrade=None)

        fut = self._upgrade_pool.submit(
            self._upgrade_in_background, query, limit, plan, list(calls),
            intent, available, deadline_at, start, on_upgrade, scope,
            evidence,
        )
        return StreamingResponse(initial=initial, upgrade=fut)

    def _build_response(self, *, query: str, intent: str, plan: Plan,
                        calls: list["BrainCall"], fused: list[Result], limit: int,
                        confidence: float, raw_confidence: float,
                        corroboration: dict, conflicts: list, escalated: bool,
                        start: float, phase: str,
                        principal: Optional[str] = None,
                        evidence: Evidence | None = None) -> Response:
        results = fused[:limit]
        injection_detected = self._postprocess(results)
        called = [c.brain for c in calls]
        outcomes = [
            {"brain": c.brain, "status": c.status, "count": c.count,
             "rejected": c.rejected, "cached": c.cached,
             "latency_ms": round(c.latency_ms, 2)}
            for c in calls
        ]
        latency_ms = (perf_counter() - start) * 1000.0
        return Response(
            query=query, intent=intent, results=results, confidence=confidence,
            raw_confidence=raw_confidence,
            plan=plan, brains_called=called, latency_ms=latency_ms,
            brain_outcomes=outcomes, corroboration=corroboration, conflicts=conflicts,
            escalated=escalated, injection_detected=injection_detected,
            phase=phase, principal=principal,
            gate_signal=evidence.confidence if evidence else 0.0,
            gate_evidence=evidence.as_dict() if evidence else {},
            limit=limit if isinstance(limit, int) else None,
        )

    def _upgrade_in_background(self, query: str, limit: int, plan: Plan,
                                prior_calls: list["BrainCall"], intent: str,
                                available: list[str], deadline_at: float | None,
                                start: float,
                                on_upgrade: Callable[[Response], None] | None,
                                scope: _Scope,
                                evidence: Evidence | None = None,
                                ) -> Response:
        extra = [b for b in available if b not in plan.brains]
        calls = list(prior_calls)
        if extra and (deadline_at is None or perf_counter() < deadline_at):
            calls += self._fan_out(extra, query, limit, deadline_at, scope)
        cons: Consensus = cross_reference(
            [c.results for c in calls if c.results], intent,
            scope.gate.competence, lineage_of=self.lineage_of,
            cut_off=_cut_off(calls, limit),
        )
        confidence = self.calibrator.transform(cons.confidence)
        upgraded = self._build_response(
            query=query, intent=intent, plan=plan, calls=calls,
            fused=cons.results, limit=limit, confidence=confidence,
            raw_confidence=cons.confidence,
            corroboration=cons.corroboration, conflicts=cons.conflicts,
            escalated=True, start=start, phase="upgraded",
            principal=scope.principal, evidence=evidence,
        )
        self._emit(upgraded)
        if on_upgrade:
            try:
                on_upgrade(upgraded)
            except Exception:
                # Callbacks must never break the engine.
                pass
        return upgraded

    def close(self) -> None:
        self._upgrade_pool.shutdown(wait=False, cancel_futures=True)
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ── internals ──────────────────────────────────────────────────────────

    def _authorize(self, principal: Optional[str], gate: str,
                   accuracy_hint: Optional[str]) -> None:
        if gate != "auto" and not self.authorizer(principal, gate):
            raise UnauthorizedMode(f"principal={principal!r} cannot use gate={gate!r}")
        if accuracy_hint == "high" and not self.authorizer(principal, "accuracy_high"):
            raise UnauthorizedMode(f"principal={principal!r} cannot use accuracy_hint=high")

    def _scope(self, principal: Optional[str]) -> _Scope:
        """The trust policy and gate this principal's recall runs under."""
        scope = self._tenant_scope(principal)
        if scope.gate is not self.gate and not self._gate_active():
            # The router's own gate is the master switch. Switched off or
            # suspended, it is off for every tenant, including those with
            # gate settings of their own.
            scope = replace(scope, gate=self.gate)
        return scope

    @staticmethod
    def _use_strength(gate: object) -> bool:
        """Whether this gate lets match strength count. A gate written before
        there was such a setting (any object with `plan`, `should_escalate` and
        `competence`) has no `config`, and gets the default."""
        return bool(getattr(getattr(gate, "config", None), "use_match_strength", True))

    def _gate_active(self) -> bool:
        config = getattr(self.gate, "config", None)
        return config.active() if config is not None else True

    def _tenant_scope(self, principal: Optional[str]) -> _Scope:
        tenants = self._tenants
        if tenants is None:
            return _Scope(principal, self.trust_policy, self.gate)
        try:
            if callable(tenants):
                config = tenants(principal)
            else:
                config = tenants.get(principal) if principal is not None else None
            if config is None:
                if self._strict_tenants:
                    raise LookupError("no tenant configuration for this principal")
                return _Scope(principal, self.trust_policy, self.gate)
            if not isinstance(config, TenantConfig):
                raise TypeError(f"expected a TenantConfig, got {type(config).__name__}")
            gate = self.gate if config.gate is None else config.gate
            if isinstance(gate, GateConfig):
                # The tenant changes the gate's settings, not what the gate
                # knows about the brains: keep the router gate's competence,
                # which may differ from what the brains declare.
                gate = Gate(gate, getattr(self.gate, "competence", self._competence))
            scope = _Scope(principal, config.trust_policy or self.trust_policy, gate)
        except Exception as e:
            # Refuse rather than fall back: the router's defaults may be more
            # permissive than the policy this tenant was meant to have.
            raise TenantConfigError(
                f"could not resolve tenant configuration for principal={principal!r}") from e
        return scope

    def _fan_out(self, names: list[str], query: str, limit: int,
                 deadline_at: float | None = None,
                 scope: _Scope | None = None) -> list[BrainCall]:
        if not names:
            return []
        scope = scope or _Scope(None, self.trust_policy, self.gate)
        principal = scope.principal
        # Cache hits short-circuit the pool submission entirely.
        cached: dict[str, list[Result]] = {}
        live_names: list[str] = []
        for name in names:
            hit = self._cache_get(name, query, limit, principal)
            if hit is not None:
                cached[name] = [derive(r, brain=name) for r in hit]
            else:
                live_names.append(name)

        measure = self._use_strength(scope.gate)
        futures = {n: self._pool.submit(self._call_one, n, query, limit, measure)
                   for n in live_names}
        calls: list[BrainCall] = []
        for name in names:
            t0 = perf_counter()
            if name in cached:
                raw = cached[name]
                kept, rejected = self._enforce_trust(name, raw, scope.trust_policy)
                calls.append(BrainCall(
                    brain=name, status="cached" if kept else "empty",
                    count=len(kept), rejected=rejected,
                    latency_ms=(perf_counter() - t0) * 1000.0,
                    results=kept, cached=True,
                ))
                continue

            per_call_timeout = self.timeout_s
            if deadline_at is not None:
                remaining = deadline_at - perf_counter()
                if remaining <= 0:
                    futures[name].cancel()
                    calls.append(BrainCall(
                        brain=name, status="timeout", count=0, rejected=0,
                        latency_ms=0.0, error="deadline exceeded",
                    ))
                    continue
                per_call_timeout = min(per_call_timeout, remaining)
            try:
                # What the brain raised is asked for, not re-raised here:
                # a brain is third-party code, and whatever it raises
                # (SystemExit, CancelledError, anything) is that brain's
                # failure. An interrupt of THIS thread (Ctrl-C while waiting)
                # still propagates, which `except BaseException` around
                # `result()` would have swallowed.
                raised = futures[name].exception(timeout=per_call_timeout)
                if raised is not None:
                    kept, rejected, status, error = [], 0, "error", repr(raised)
                else:
                    results = futures[name].result()
                    self._cache_set(name, query, limit, principal, results)
                    kept, rejected = self._enforce_trust(name, results, scope.trust_policy)
                    status = "ok" if kept else ("rejected" if rejected else "empty")
                    error = None
            except FuturesTimeout:
                futures[name].cancel()
                kept, rejected, status = [], 0, "timeout"
                error = f"exceeded {per_call_timeout:.3f}s"
            except Exception as e:  # not the brain's own error: a cancelled future, a bug here
                kept, rejected, status, error = [], 0, "error", repr(e)
            calls.append(BrainCall(
                brain=name, status=status, count=len(kept), rejected=rejected,
                latency_ms=(perf_counter() - t0) * 1000.0, error=error, results=kept,
            ))
        return calls

    @staticmethod
    def _should_escalate(gate: Gate, override: str, intent: str, signal: float,
                         accuracy_hint: Optional[str]) -> bool:
        # gate="off" for this call switches the gate's decisions off, the same
        # as GateConfig(enabled=False): take the fallback plan and stop there.
        if override == "off":
            return False
        return gate.should_escalate(intent, signal, accuracy_hint)

    def _gate_decision(self, scope: _Scope, override: str, plan: Plan,
                       calls: list[BrainCall], intent: str, limit: int,
                       accuracy_hint: Optional[str],
                       ) -> tuple[Evidence, list[dict], bool]:
        """Evidence for this first tier, conflicts found in it, and whether to
        escalate."""
        evidence = self._evidence(calls, intent, limit, scope.gate)
        if self._should_escalate(scope.gate, override, intent, evidence.confidence,
                                 accuracy_hint):
            return evidence, [], True
        # The gate is about to stop at the first tier. Cross-reference would
        # have checked the results against each other, and stopping must not
        # skip that. Only done where a conflict could change the outcome: not
        # when the plan cross-references anyway, and not when the gate is off
        # or would not escalate even on a zero signal.
        if plan.cross_reference or not self._should_escalate(
                scope.gate, override, intent, 0.0, accuracy_hint):
            return evidence, [], False
        conflicts = self._first_tier_conflicts(calls)
        if not conflicts:
            return evidence, [], False
        return contradicted(evidence), conflicts, True

    def _evidence(self, calls: list[BrainCall], intent: str, limit: int,
                  gate: Gate | None = None) -> Evidence:
        """The gate's signal for this first tier (see `router.evidence`).
        Never raises: a signal that cannot be computed is no evidence, which
        escalates."""
        try:
            countable = isinstance(limit, int) and not isinstance(limit, bool)
            tier = [
                TierResult(
                    brain=c.brain, results=c.results,
                    # Count what the brain returned, before trust rejection:
                    # that is what says whether it had more to give.
                    exhaustive=(countable and c.status not in ("error", "timeout")
                                and c.count + c.rejected < limit),
                    failed=c.status in ("error", "timeout"),
                )
                for c in calls
            ]
            gate = gate or self.gate
            return assess(tier, intent, gate.competence, self.lineage_of,
                          first_party=_first_party,
                          use_strength=self._use_strength(gate))
        except Exception:
            return NO_EVIDENCE

    @staticmethod
    def _first_tier_conflicts(calls: list[BrainCall]) -> list[dict]:
        """Conflicts between different sources in the first tier. A document
        that states two things about one subject is not a disagreement that
        other brains could settle, so conflicts inside a single origin do not
        count here. Never raises."""
        try:
            by_origin: dict[str, list[Result]] = {}
            for c in calls:
                for r in c.results:
                    by_origin.setdefault(r.origin, []).append(r)
            return [
                conflict for conflict in detect_conflicts(by_origin)
                if contradicts(conflict)
            ]
        except Exception:
            return []

    def _call_one(self, name: str, query: str, limit: int,
                  measure: bool = True) -> list[Result]:
        brain = self.brains[name]
        out = brain.search(query, limit=limit)
        # How strong each match is in absolute terms, for a brain that matches
        # words and does not say so itself (see `fusion.strength`), unless the
        # gate this call runs under does not use it. The query's terms are
        # worked out once per call, not per result.
        wanted = (query_terms(query)
                  if measure and getattr(brain, "match_strength", "") == "lexical"
                  else frozenset())
        # Copy before tagging so a brain returning cached/shared Result objects
        # is not mutated under concurrent fan-out. A result without an origin
        # is keyed by its id everywhere downstream, so make the id its origin
        # here: the trust check must classify the same string fusion joins on,
        # or an empty origin would slip a forged id past the trust ceiling.
        tagged: list[Result] = []
        for r in out:
            changes: dict = {"brain": name, "origin": str(r.origin or r.id)}
            # Only when measuring; `derive` copies without calling the
            # result's __init__, so a Result subclass written before
            # `strength` existed (its own __init__) still goes through.
            if wanted and r.strength is None:
                changes["strength"] = coverage(wanted, r.text)
            tagged.append(derive(r, **changes))
        return tagged

    def _cache_get(self, name: str, query: str, limit: int,
                   principal: Optional[str]) -> list[Result] | None:
        if self.cache is None:
            return None
        # Principal in the key prevents cross-tenant cache leaks even when two
        # tenants ask the same query.
        return self.cache.get((principal, name, normalize_query(query), limit))

    def _cache_set(self, name: str, query: str, limit: int,
                   principal: Optional[str], results: list[Result]) -> None:
        if self.cache is None:
            return
        # Store untagged copies so the cache layer doesn't pin per-fan-out
        # brain stamping into shared state.
        snap = [derive(r, brain="") for r in results]
        self.cache.set((principal, name, normalize_query(query), limit), snap)

    def _enforce_trust(self, brain_name: str, results: list[Result],
                       trust_policy: TrustPolicy | None = None,
                       ) -> tuple[list[Result], int]:
        """Drop results whose origin resolves to a stricter tier than the
        brain's declared ceiling. Annotates kept results with trust metadata."""
        policy = trust_policy or self.trust_policy
        ceiling = self.brains[brain_name].trust
        kept: list[Result] = []
        rejected = 0
        for r in results:
            tier = policy.classify(r.origin)
            if tier.rank < ceiling.rank:
                # Brain is trying to surface content from a stricter tier than
                # it should have access to — drop.
                rejected += 1
                continue
            new_meta = dict(r.metadata)
            new_meta["trust"] = tier.value
            kept.append(derive(r, metadata=new_meta))
        return kept, rejected

    def _postprocess(self, results: list[Result]) -> list[dict]:
        """Optionally render each result for safe LLM consumption; in either
        case, return a list of injection-pattern hits for observability."""
        hits: list[dict] = []
        for r in results:
            tier = Trust(r.metadata.get("trust", Trust.UNTRUSTED.value))
            rendered = render(r.text, r.origin, tier)
            if rendered.detected:
                hits.append({"origin": r.origin, "brain": r.brain,
                             "patterns": rendered.detected})
            if self.sanitize_output:
                # Kept so a caller that renders for itself (the MCP server
                # adds a per-response id to the markers) starts from the
                # content, not from text that is already wrapped.
                r.metadata["unrendered_text"] = r.text
                r.text = rendered.text
                r.metadata["safe_render"] = True
            else:
                r.metadata["safe_render"] = False
        return hits

    def _emit(self, resp: Response) -> None:
        event = {
            "ts": wall_time(),
            "principal": resp.principal,
            "query_hash": query_fingerprint(resp.query),
            "query_len": len(resp.query),
            "intent": resp.intent,
            "plan_mode": resp.plan.mode,
            "plan_brains": resp.plan.brains,
            "plan_reason": resp.plan.reason,
            "brains_called": resp.brains_called,
            "brain_outcomes": resp.brain_outcomes,
            "escalated": resp.escalated,
            "confidence": resp.confidence,
            "raw_confidence": resp.raw_confidence,
            "gate_signal": resp.gate_signal,
            "gate_evidence": resp.gate_evidence,
            "limit": resp.limit,
            "schema_version": EVENT_SCHEMA_VERSION,
            "result_count": len(resp.results),
            "conflict_count": len(resp.conflicts),
            "injection_count": len(resp.injection_detected),
            "latency_ms": round(resp.latency_ms, 2),
        }
        if self.log_queries:
            event["query"] = resp.query
        try:
            self.telemetry.record(event)
        except Exception:
            # Telemetry must never break recall.
            pass


def _cut_off(calls: list[BrainCall], limit: object) -> set[str]:
    """Brains that filled the result limit and so may have had more. Counts
    what the brain returned, before trust rejection."""
    if not isinstance(limit, int) or isinstance(limit, bool):
        return {c.brain for c in calls if c.results}
    return {c.brain for c in calls if c.results and c.count + c.rejected >= limit}


def _first_party(r: Result) -> bool:
    """Content that may be relied on without corroboration: the tiers that
    sanitization does not neutralize (SYSTEM, INTERNAL)."""
    try:
        tier = Trust(r.metadata.get("trust", Trust.UNTRUSTED.value))
    except ValueError:
        return False
    return tier.rank < Trust.SHARED.rank
