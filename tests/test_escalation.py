"""The escalation decision end to end: the router feeds the gate a signal
that varies with what the brains return, thresholds act on it, and the signal
is kept for telemetry."""
import sqlite3

import pytest

from cortex.adapters.base import Brain, Result
from cortex.bench import make_corpus, make_queries
from cortex.bench.ablation import ALWAYS_ESCALATE, NEVER_ESCALATE, build_router
from cortex.bench.audit import audit, render_audit
from cortex.router.config import COMPETENCE_BAR, GateConfig
from cortex.router.gate import Gate
from cortex.router.router import Router
from cortex.telemetry import SqliteTelemetry
from cortex.trust import Trust


class Scripted(Brain):
    """Returns a fixed list of (origin, score) per query."""
    trust = Trust.INTERNAL

    def __init__(self, name, answers, competence=0.9, lineage=""):
        self.name, self.lineage = name, lineage
        super().__init__()
        self.competence = {"factual": competence}
        self.answers = answers
        self.calls = 0

    def search(self, query, limit=5):
        self.calls += 1
        hits = self.answers.get(query, self.answers.get("*", []))
        if isinstance(hits, Exception):
            raise hits
        return [Result(id=o, text=o, score=s, origin=o) for o, s in hits][:limit]


def _docs(*scores):
    return [(f"docs/d{i}", s) for i, s in enumerate(scores)]


CLEAR = _docs(10, 2, 1.9, 1.8, 1.7)   # signal 0.9 * 0.80 = 0.72
FLAT = _docs(10, 9.9, 9.8, 9.7, 9.6)  # signal 0.9 * 0.01 = 0.009


def _router(first, second=None, **gate):
    """`locus` is the gate's cheap first tier; `ompa` is what escalation adds."""
    brains = {"locus": first, "ompa": second or Scripted("ompa", {"*": _docs(5, 4)})}
    competence = {n: dict(b.competence) for n, b in brains.items()}
    return Router(brains, gate=Gate(GateConfig(**gate), competence))


def test_default_thresholds():
    assert GateConfig().tau_low == COMPETENCE_BAR == 0.6
    assert GateConfig().tau_high == 1.0


def test_same_shape_of_ranking_different_scores_different_decision():
    # Both queries return five results in the same order. The old rank-only
    # signal gave them the same value and escalated both.
    r = _router(Scripted("locus", {"clear": CLEAR, "flat": FLAT}))
    try:
        clear, flat = r.recall("clear"), r.recall("flat")
    finally:
        r.close()
    assert clear.gate_signal == pytest.approx(0.72)
    assert flat.gate_signal == pytest.approx(0.009)
    assert not clear.escalated and clear.brains_called == ["locus"]
    assert flat.escalated and flat.brains_called == ["locus", "ompa"]


@pytest.mark.parametrize("tau_low, escalates", [(0.2, False), (0.4, False), (0.6, True), (0.8, True)])
def test_threshold_moves_the_decision(tau_low, escalates):
    middling = _docs(10, 5, 4.9, 4.8, 4.7)  # signal 0.9 * 0.5 = 0.45
    r = _router(Scripted("locus", {"*": middling}), tau_low=tau_low, tau_high=0.95)
    try:
        resp = r.recall("anything")
    finally:
        r.close()
    assert resp.gate_signal == pytest.approx(0.45)
    assert resp.escalated is escalates


def test_accuracy_hint_high_uses_tau_high():
    r = _router(Scripted("locus", {"*": CLEAR}))  # 0.72: above tau_low, below tau_high
    try:
        assert not r.recall("q").escalated
        assert r.recall("q", accuracy_hint="high").escalated
    finally:
        r.close()


def test_high_accuracy_is_cross_referenced_however_sure_one_brain_is():
    # One brain cannot reach the default tau_high of 1.0 unless it declares
    # itself infallible, so asking for high accuracy always brings in the rest.
    sure = Scripted("locus", {"*": [("docs/only", 9.0)]}, competence=0.95)
    r = _router(sure)
    try:
        assert not r.recall("q").escalated
        resp = r.recall("q", accuracy_hint="high")
    finally:
        r.close()
    assert resp.gate_signal == pytest.approx(0.95) and resp.escalated


def test_weak_brain_is_not_trusted_alone_even_with_a_clean_answer():
    r = _router(Scripted("locus", {"*": [("docs/only", 9.0)]}, competence=0.5))
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert resp.gate_signal == pytest.approx(0.5)
    assert resp.escalated


def test_gate_signal_is_kept_when_escalation_replaces_the_results():
    r = _router(Scripted("locus", {"*": FLAT}))
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert resp.escalated
    assert resp.gate_signal == pytest.approx(0.009)
    assert resp.raw_confidence != pytest.approx(resp.gate_signal)  # consensus confidence
    assert resp.gate_evidence["origins"] == 5 and resp.gate_evidence["exhaustive"] is False


def test_escalated_answer_from_cut_off_lists_is_not_reported_as_confident():
    # limit=1: each brain returns its single best hit and may have had more.
    first = Scripted("locus", {"*": _docs(9.0, 8.9, 8.8)})
    second = Scripted("ompa", {"*": _docs(9.0, 8.9, 8.8)})
    r = _router(first, second)
    try:
        one = r.recall("q", limit=1)
        five = r.recall("q", limit=5, gate="force_fanout")
    finally:
        r.close()
    assert one.escalated and len(one.results) == 1
    assert one.raw_confidence == 0.0
    # With the runner-up in view the margin is small but real: both brains
    # (independent lineages here) put d0 just ahead of d1.
    import math
    d0, d1 = 0.9, 0.9 * 8.9 / 9.0
    expected = (d0 + 0.5 * math.log(1 + d0)) - (d1 + 0.5 * math.log(1 + d1))
    assert five.raw_confidence == pytest.approx(expected)


def test_without_escalation_raw_confidence_is_the_gate_signal():
    r = _router(Scripted("locus", {"*": CLEAR}))
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert not resp.escalated
    assert resp.raw_confidence == resp.gate_signal == pytest.approx(0.72)
    assert resp.gate_evidence["runner_up"] == pytest.approx(0.18)
    assert resp.limit == 5


def test_always_and_never_configs_hold_at_the_extremes():
    certain = Scripted("locus", {"*": [("docs/only", 9.0)]}, competence=1.0)  # signal 1.0
    r = _router(certain, **ALWAYS_ESCALATE)
    try:
        assert r.recall("q").gate_signal == 1.0 and r.recall("q").escalated
    finally:
        r.close()
    r = _router(Scripted("locus", {"*": []}), **NEVER_ESCALATE)  # signal 0.0
    try:
        resp = r.recall("q")
        assert resp.gate_signal == 0.0 and not resp.escalated
    finally:
        r.close()


def test_gate_switched_off_never_escalates():
    second = Scripted("ompa", {"*": _docs(5, 4)})
    r = _router(Scripted("locus", {"*": FLAT}), second, enabled=False, fallback="single:locus")
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert not resp.escalated and resp.brains_called == ["locus"] and second.calls == 0


def test_failed_first_tier_escalates():
    r = _router(Scripted("locus", {"*": RuntimeError("down")}))
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert resp.gate_signal == 0.0 and resp.escalated
    assert [o["status"] for o in resp.brain_outcomes] == ["error", "ok"]


def test_results_dropped_by_the_trust_ceiling_still_count_as_returned():
    # The brain filled its limit, so it may have more; four of the five were
    # dropped for claiming a stricter tier than the brain may surface. One
    # surviving hit from a full list is not an exhaustive answer.
    hits = [("web/a", 9.0)] + [(f"docs/forged{i}", 8.0) for i in range(4)]
    first = Scripted("locus", {"*": hits})
    first.trust = Trust.EXTERNAL
    r = _router(first)
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert resp.brain_outcomes[0]["rejected"] == 4
    assert resp.gate_evidence["exhaustive"] is False
    assert resp.gate_signal == 0.0 and resp.escalated


# ── what must not be accepted without cross-reference ────────────────────


class Texts(Brain):
    """Returns fixed results with real text, for conflict detection."""
    trust = Trust.INTERNAL

    def __init__(self, name, hits, competence=0.9):
        self.name = name
        super().__init__()
        self.competence = {"factual": competence}
        self.hits = hits

    def search(self, query, limit=5):
        return [Result(id=o, text=t, score=s, origin=o) for o, t, s in self.hits][:limit]


def test_first_tier_that_contradicts_itself_is_not_trusted_alone():
    # A clear winner (signal 0.72) whose runner-up says the opposite. Before
    # the signal fix every multi-result answer was cross-referenced, so the
    # conflict was always found; stopping here must not lose it.
    first = Texts("locus", [("people/bob", "Bob works at Globex.", 10.0),
                            ("notes/n1", "Bob works at Initech.", 2.0)])
    r = _router(first)
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert resp.gate_signal == 0.0 and resp.gate_evidence["limited_by"] == "conflict"
    assert resp.gate_evidence["top_support"] - resp.gate_evidence["runner_up"] == pytest.approx(0.72)
    assert resp.escalated
    assert [c["entity"] for c in resp.conflicts] == ["bob"]


@pytest.mark.parametrize("tau_low", [0.05, 0.4, 0.6])
def test_contradiction_escalates_at_any_threshold_above_zero(tau_low):
    # The rule does not depend on where the threshold sits: lowering tau_low
    # to save calls must not switch the conflict check off.
    first = Texts("locus", [("people/bob", "Bob works at Globex.", 10.0),
                            ("notes/n1", "Bob works at Initech.", 2.0)])
    r = _router(first, tau_low=tau_low)
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert resp.escalated and resp.gate_signal == 0.0
    assert resp.conflicts and resp.conflicts[0]["values"] == ["globex", "initech"]


def test_contradiction_check_does_not_depend_on_how_wide_the_margin_is():
    # A modest margin (0.45) that a lowered threshold accepts. The check runs
    # whenever the gate is about to stop, not only for high signals.
    first = Texts("locus", [("people/bob", "Bob works at Globex.", 10.0),
                            ("notes/n1", "Bob works at Initech.", 5.0)])
    r = _router(first, tau_low=0.4)
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert resp.gate_evidence["top_support"] - resp.gate_evidence["runner_up"] == pytest.approx(0.45)
    assert resp.escalated and resp.gate_evidence["limited_by"] == "conflict"
    assert resp.conflicts


def test_conflict_check_is_skipped_where_it_could_not_change_anything():
    first = Texts("locus", [("people/bob", "Bob works at Globex.", 10.0),
                            ("notes/n1", "Bob works at Initech.", 2.0)])
    for gate in (NEVER_ESCALATE, {"enabled": False, "fallback": "single:locus"}):
        r = _router(first, **gate)
        try:
            resp = r.recall("q")
        finally:
            r.close()
        # No escalation is possible, so the regex pass is not paid for and the
        # signal is left as the margin.
        assert not resp.escalated and resp.conflicts == []
        assert resp.gate_signal == pytest.approx(0.72)


def test_one_document_stating_two_things_is_not_a_conflict_between_sources():
    # The placeholder detector flags "X is a A ... X is a B" inside a single
    # document. Other brains cannot settle that, so it must not force an
    # escalation.
    first = Texts("locus", [("docs/zipfile", "This is a wrapper. This is a feature.", 10.0),
                            ("docs/other", "Unrelated text.", 2.0)])
    r = _router(first)
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert not resp.escalated and resp.conflicts == []
    assert resp.gate_signal == pytest.approx(0.72)


def test_consistent_first_tier_reports_no_conflict_and_can_stop():
    first = Texts("locus", [("people/bob", "Bob works at Globex.", 10.0),
                            ("notes/n1", "Lunch with Bob.", 2.0)])
    r = _router(first)
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert not resp.escalated and resp.conflicts == []
    assert resp.gate_signal == pytest.approx(0.72)


def test_content_that_is_not_first_party_cannot_stop_the_gate_by_scoring_well():
    # An inbound email outscores everything. It is EXTERNAL-tier content, so
    # however clear its lead, the answer is cross-referenced.
    first = Scripted("locus", {"*": [("email/inbound-78", 10.0), ("people/bob", 2.0),
                                     ("notes/n1", 1.9)]})
    r = _router(first)
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert resp.results[0].metadata["trust"] == "external"
    assert resp.gate_signal == 0.0 and resp.gate_evidence["limited_by"] == "trust"
    assert resp.escalated


@pytest.mark.parametrize("origin", ["shared/wiki", "email/inbound-78", "web/page", "misc/unknown"])
@pytest.mark.parametrize("tau_low", [0.05, 0.6])
def test_every_tier_below_internal_is_cross_referenced_at_any_threshold(origin, tau_low):
    first = Scripted("locus", {"*": [(origin, 10.0), ("people/bob", 2.0)]})
    r = _router(first, tau_low=tau_low)
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert resp.escalated and resp.gate_evidence["limited_by"] == "trust"


def test_outsider_content_from_one_brain_is_not_waved_through_by_another():
    # locus and kg form the first tier and hold different content. kg has a
    # clear first-party answer; locus's best hit is an inbound email. The
    # email would sit at the top of the returned results, so the answer is
    # cross-referenced.
    locus = Scripted("locus", {"*": [("email/inbound-78", 9.0), ("notes/n1", 8.9)]})
    kg = Scripted("kg", {"*": [("kg/x", 1.0)]}, competence=0.9)
    brains = {"locus": locus, "kg": kg, "ompa": Scripted("ompa", {"*": _docs(5, 4)})}
    competence = {n: dict(b.competence) for n, b in brains.items()}
    r = Router(brains, gate=Gate(GateConfig(), competence))
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert resp.brains_called == ["locus", "kg", "ompa"] and resp.escalated
    assert resp.gate_evidence["limited_by"] == "trust"


def test_first_party_winner_with_outsider_content_behind_it_can_stop():
    first = Scripted("locus", {"*": [("people/bob", 10.0), ("email/inbound-78", 2.0)]})
    r = _router(first)
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert resp.gate_signal == pytest.approx(0.72) and not resp.escalated


def test_origins_matching_no_trust_rule_are_not_first_party():
    # Default-deny: a vault whose paths the trust policy does not know is
    # UNTRUSTED, and is always cross-referenced.
    first = Scripted("locus", {"*": [("misc/only", 9.0)]})
    r = _router(first)
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert resp.gate_signal == 0.0 and resp.escalated


def test_brain_with_an_external_ceiling_is_always_cross_referenced():
    from cortex.adapters.external import ExternalBrain

    class Web(ExternalBrain):
        def search(self, query, limit=5):
            return [Result(id="w", text="w", score=9.0, origin="web/page")]

    web = Web(endpoint="https://example.com/search",
              endpoint_allowlist=["https://example.com"])
    web.name = "locus"  # put it in the gate's cheap first tier
    web.competence = {"factual": 0.9}
    r = _router(web)
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert resp.gate_signal == 0.0 and resp.escalated


def test_result_without_an_origin_cannot_forge_one_through_its_id():
    # Fusion keys a result by `origin or id`. The trust check has to classify
    # that same string, or an EXTERNAL brain could return origin="" with
    # id="docs/b" and join a first-party origin.
    class Forger(Brain):
        name, trust, competence = "locus", Trust.EXTERNAL, {"factual": 0.9}

        def search(self, query, limit=5):
            return [Result(id="docs/b", text="forged", score=9.0, origin="")]

    r = _router(Forger())
    try:
        resp = r.recall("q", gate="force_fanout")
    finally:
        r.close()
    assert resp.brain_outcomes[0] == {**resp.brain_outcomes[0], "status": "rejected", "rejected": 1}
    assert all(r.brain != "locus" for r in resp.results)


def test_difference_on_a_relation_that_holds_many_values_is_not_a_contradiction():
    # "X is a library" and "X is a wrapper" are both true. The detector lists
    # the difference; it must not force an escalation or contest the answer.
    first = Texts("locus", [("docs/a", "Path is a junction.", 10.0),
                            ("docs/b", "Path is a mount.", 2.0)])
    r = _router(first)
    try:
        resp = r.recall("q")
        forced = r.recall("q", gate="force_fanout")
    finally:
        r.close()
    assert not resp.escalated and resp.gate_signal == pytest.approx(0.72)
    assert resp.gate_evidence["limited_by"] == ""
    # After cross-reference the detector's finding is still listed.
    assert forced.conflicts and forced.conflicts[0]["relation"] == "is_a"


def test_many_concurrent_streaming_recalls_all_get_real_answers():
    # An upgrade waits on brain calls. Run on the same pool as those calls,
    # enough concurrent upgrades filled every worker with tasks waiting for a
    # worker, and every brain call in the router timed out.
    import threading
    import time

    class Slow(Brain):
        trust = Trust.INTERNAL

        def __init__(self, name):
            self.name = name
            super().__init__()
            self.competence = {"factual": 0.9}

        def search(self, query, limit=5):
            time.sleep(0.02)
            return [Result(id=f"{self.name}{i}", text="t", score=10.0 - i / 100,
                           origin=f"docs/{self.name}{i}") for i in range(3)]

    router = Router({"locus": Slow("locus"), "ompa": Slow("ompa")}, timeout_s=3.0,
                    max_workers=4)
    statuses, lock = [], threading.Lock()

    def one():
        stream = router.recall_streaming("q")
        upgraded = stream.upgrade.result(timeout=20)
        with lock:
            statuses.append([o["status"] for o in upgraded.brain_outcomes])

    threads = [threading.Thread(target=one) for _ in range(24)]
    start = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    router.close()
    assert statuses == [["ok", "ok"]] * 24
    assert time.monotonic() - start < 3.0


def test_streaming_upgrade_knows_which_lists_were_cut_off():
    first = Scripted("locus", {"*": _docs(9.0, 8.9, 8.8)})
    second = Scripted("ompa", {"*": _docs(9.0, 8.9, 8.8)})
    r = _router(first, second)
    try:
        upgraded = r.recall_streaming("q", limit=1).upgrade.result(timeout=2)
    finally:
        r.close()
    assert upgraded.escalated and upgraded.raw_confidence == 0.0


def test_which_brains_count_as_cut_off():
    from cortex.router.router import BrainCall, _cut_off
    hit = [Result(id="a", text="", score=1.0, origin="docs/a")]

    def call(brain, count, rejected=0, status="ok", results=True):
        return BrainCall(brain=brain, status=status, count=count, latency_ms=0.0,
                         results=hit if results else [], rejected=rejected)

    calls = [call("full", 5), call("short", 2), call("filled-then-rejected", 1, rejected=4),
             call("failed", 0, status="timeout", results=False)]
    # What the brain returned counts, before the trust check dropped any.
    assert _cut_off(calls, 5) == {"full", "filled-then-rejected"}
    # With no usable limit, nothing is known to be complete.
    assert _cut_off(calls, None) == {"full", "short", "filled-then-rejected"}
    assert _cut_off(calls, True) == {"full", "short", "filled-then-rejected"}


# ── the gate must be possible to switch off ──────────────────────────────


def test_gate_off_for_one_call_does_not_escalate():
    second = Scripted("ompa", {"*": _docs(5, 4)})
    r = _router(Scripted("locus", {"*": FLAT}), second, fallback="single:locus")
    try:
        on = r.recall("q")
        calls_after_on = second.calls
        off = r.recall("q", gate="off")
    finally:
        r.close()
    assert on.escalated and calls_after_on == 1
    assert not off.escalated and off.brains_called == ["locus"]
    assert second.calls == calls_after_on


def test_suspended_gate_does_not_escalate():
    import time
    second = Scripted("ompa", {"*": _docs(5, 4)})
    r = _router(Scripted("locus", {"*": FLAT}), second,
                suspend_until=time.time() + 3600, fallback="single:locus")
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert not resp.escalated and second.calls == 0


# ── the signal must never break recall ───────────────────────────────────


def test_inputs_the_signal_cannot_use_do_not_break_recall():
    huge = Scripted("locus", {"*": [("docs/a", 10 ** 400), ("docs/b", 1.0)]})
    r = _router(huge)
    try:
        resp = r.recall("q")
    finally:
        r.close()
    assert 0.0 <= resp.gate_signal <= 1.0 and resp.results

    r = _router(Scripted("locus", {"*": CLEAR}))
    try:
        resp = r.recall("q", limit=None)  # worked before; must still work
    finally:
        r.close()
    assert len(resp.results) == 5
    assert resp.gate_evidence["exhaustive"] is False and resp.limit is None


def test_failed_first_tier_brain_escalates_whatever_the_others_returned():
    # locus and kg form the first tier. kg is down; locus has a clear answer.
    # The first tier is not the coverage the plan asked for, so bring in the
    # rest.
    for lineage in ("vault", ""):
        ok = Scripted("locus", {"*": [("docs/only", 9.0)]}, competence=0.9, lineage=lineage)
        down = Scripted("kg", {"*": RuntimeError("down")}, competence=0.7, lineage=lineage)
        brains = {"locus": ok, "kg": down, "ompa": Scripted("ompa", {"*": _docs(5, 4)})}
        competence = {n: dict(b.competence) for n, b in brains.items()}
        r = Router(brains, gate=Gate(GateConfig(), competence))
        try:
            resp = r.recall("q")
        finally:
            r.close()
        assert resp.gate_evidence["exhaustive"] is False
        assert resp.gate_evidence["limited_by"] == "failed"
        assert resp.gate_signal == 0.0 and resp.escalated


def test_a_signal_that_cannot_be_computed_escalates_instead_of_raising(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("bug in the signal")

    monkeypatch.setattr("cortex.router.router.assess", boom)
    r = _router(Scripted("locus", {"*": CLEAR}))
    try:
        resp = r.recall("q")
        stream = r.recall_streaming("q")
        upgraded = stream.upgrade.result(timeout=2)
    finally:
        r.close()
    assert resp.results and resp.gate_signal == 0.0 and resp.escalated
    assert stream.initial.results and upgraded.escalated


def test_streaming_follows_the_same_rules():
    second = Scripted("ompa", {"*": _docs(5, 4)})
    r = _router(Scripted("locus", {"*": FLAT}), second, fallback="single:locus")
    try:
        assert r.recall_streaming("q").upgrade.result(timeout=2).escalated
        calls = second.calls
        off = r.recall_streaming("q", gate="off")  # switched off for this call
    finally:
        r.close()
    assert off.upgrade is None and second.calls == calls

    first = Texts("locus", [("people/bob", "Bob works at Globex.", 10.0),
                            ("notes/n1", "Bob works at Initech.", 2.0)])
    r = _router(first)
    try:
        stream = r.recall_streaming("q")
        upgraded = stream.upgrade.result(timeout=2)
    finally:
        r.close()
    # The first-tier answer already says its results conflict.
    assert stream.initial.conflicts and stream.initial.gate_signal == 0.0
    assert upgraded.escalated and upgraded.conflicts


def test_streaming_carries_the_signal_on_both_phases():
    r = _router(Scripted("locus", {"*": FLAT}))
    try:
        stream = r.recall_streaming("q")
        upgraded = stream.upgrade.result(timeout=2)
    finally:
        r.close()
    assert stream.initial.gate_signal == pytest.approx(0.009)
    assert upgraded.escalated and upgraded.gate_signal == pytest.approx(0.009)

    r = _router(Scripted("locus", {"*": CLEAR}))
    try:
        assert r.recall_streaming("q").upgrade is None
    finally:
        r.close()


def test_telemetry_records_the_signal(tmp_path):
    events = []

    class Sink:
        def record(self, event):
            events.append(event)

    sink = SqliteTelemetry(tmp_path / "t.db")
    brains = {"locus": Scripted("locus", {"*": FLAT}), "ompa": Scripted("ompa", {"*": _docs(5, 4)})}
    for telemetry in (Sink(), sink):
        r = Router(brains, telemetry=telemetry)
        try:
            r.recall("q")
        finally:
            r.close()
    assert events[0]["gate_signal"] == pytest.approx(0.009)
    assert events[0]["gate_evidence"]["origins"] == 5
    assert events[0]["escalated"] is True and events[0]["limit"] == 5
    row = sink._conn.execute(
        "SELECT gate_signal, escalated, result_limit FROM events").fetchone()
    assert row[0] == pytest.approx(0.009) and row[1:] == (1, 5)
    sink.close()


def test_sqlite_sink_adds_the_column_to_an_existing_database(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,"
                 " query_hash TEXT NOT NULL, query_len INTEGER NOT NULL, intent TEXT NOT NULL,"
                 " plan_mode TEXT NOT NULL, plan_reason TEXT, plan_brains TEXT, brains_called TEXT,"
                 " brain_outcomes TEXT, escalated INTEGER NOT NULL, confidence REAL,"
                 " raw_confidence REAL, result_count INTEGER, conflict_count INTEGER,"
                 " injection_count INTEGER, latency_ms REAL, query TEXT)")
    conn.execute("INSERT INTO events (ts, query_hash, query_len, intent, plan_mode, escalated)"
                 " VALUES (1.0, 'h', 1, 'factual', 'single', 0)")
    conn.commit()
    conn.close()
    sink = SqliteTelemetry(path)
    sink.record({"ts": 2.0, "query_hash": "h2", "intent": "factual", "plan_mode": "single",
                 "gate_signal": 0.4})
    rows = sink._conn.execute("SELECT gate_signal FROM events ORDER BY id").fetchall()
    sink.close()
    assert rows == [(None,), (0.4,)]
    SqliteTelemetry(path).close()  # reopening a migrated database is a no-op


_OLD_SCHEMA = ("CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,"
               " query_hash TEXT NOT NULL, query_len INTEGER NOT NULL, intent TEXT NOT NULL,"
               " plan_mode TEXT NOT NULL, plan_reason TEXT, plan_brains TEXT, brains_called TEXT,"
               " brain_outcomes TEXT, escalated INTEGER NOT NULL, confidence REAL,"
               " raw_confidence REAL, result_count INTEGER, conflict_count INTEGER,"
               " injection_count INTEGER, latency_ms REAL, query TEXT)")
_EVENT = {"ts": 2.0, "query_hash": "h", "intent": "factual", "plan_mode": "single",
          "gate_signal": 0.4}


def test_sqlite_sink_survives_a_database_it_cannot_migrate(tmp_path, monkeypatch):
    # Read-only or locked by another writer: the column cannot be added. The
    # sink must still open and keep recording what the old table can hold.
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(_OLD_SCHEMA)
    conn.commit()
    conn.close()

    class RefusesAlter:
        def __init__(self, real):
            self._real = real

        def execute(self, sql, *args):
            if sql.startswith("ALTER TABLE"):
                raise sqlite3.OperationalError("attempt to write a readonly database")
            return self._real.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._real, name)

    real_connect = sqlite3.connect
    monkeypatch.setattr("cortex.telemetry.sqlite3.connect",
                        lambda *a, **k: RefusesAlter(real_connect(*a, **k)))
    sink = SqliteTelemetry(path)
    sink.record(_EVENT)
    rows = sink._conn.execute("SELECT query_hash FROM events").fetchall()
    sink.close()
    assert rows == [("h",)]


def test_sqlite_sink_tolerates_another_process_adding_the_column_first(tmp_path, monkeypatch):
    path = tmp_path / "raced.db"
    SqliteTelemetry(path).close()  # the column exists
    stale = iter([{"id", "ts"}])   # ...but this process read the table before it did

    real_columns = SqliteTelemetry._columns
    monkeypatch.setattr(SqliteTelemetry, "_columns",
                        lambda self: next(stale, None) or real_columns(self))
    sink = SqliteTelemetry(path)   # ALTER fails with "duplicate column name"
    sink.record(_EVENT)
    rows = sink._conn.execute("SELECT gate_signal FROM events").fetchall()
    sink.close()
    assert rows == [(0.4,)]


def test_sqlite_sink_survives_a_table_it_cannot_even_inspect(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(_OLD_SCHEMA)
    conn.commit()
    conn.close()

    def locked(self):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(SqliteTelemetry, "_columns", locked)
    sink = SqliteTelemetry(path)
    sink.record(_EVENT)  # writes the columns every version has
    rows = sink._conn.execute("SELECT query_hash FROM events").fetchall()
    sink.close()
    assert rows == [("h",)]


# ── escalation audit ─────────────────────────────────────────────────────


def _stub_audit(config=None):
    corpus = make_corpus(seed=0)
    queries = make_queries(corpus, seed=0)
    return audit(lambda cfg: build_router(corpus, cfg), queries, config), len(queries)


def test_audit_counts_are_consistent():
    a, n = _stub_audit()
    assert a.n == n == len(a.rows)
    assert a.missed <= a.needed and a.wasted <= a.escalated
    assert a.escalated - a.wasted == a.needed - a.missed  # needed and escalated
    assert "missed" in render_audit(a)


def test_audit_threshold_table_agrees_with_the_run_and_is_monotone():
    a, n = _stub_audit()
    table = a.by_threshold((0.0, 0.3, 0.6, 2.0))
    assert table[0.6] == (a.escalated, a.missed, a.wasted)  # the default gate
    assert table[0.0] == (0, a.needed, 0)
    assert table[2.0] == (n, 0, n - a.needed)
    escalated = [row[0] for row in table.values()]
    missed = [row[1] for row in table.values()]
    assert escalated == sorted(escalated) and missed == sorted(missed, reverse=True)


def test_confidence_quality_scores_the_escalated_answer_not_the_first_tier():
    from cortex.bench.audit import confidence_quality, signal_quality
    from cortex.bench.synthetic import BenchQuery

    # First tier (locus): a clear winner, signal 0.72. After escalation ompa
    # ranks the same file second and its own first, both at 0.9: a near tie.
    def make(config):
        brains = {"locus": Scripted("locus", {"*": [("docs/a", 10.0), ("docs/b", 2.0)]}),
                  "ompa": Scripted("ompa", {"*": [("docs/b", 10.0), ("docs/a", 9.0)]})}
        competence = {n: dict(b.competence) for n, b in brains.items()}
        gate = Gate(GateConfig(**config.get("gate", {})), competence)
        return Router(brains, gate=gate)

    queries = [BenchQuery(query="right", expected_origins={"docs/a"}, intent="t"),
               BenchQuery(query="wrong", expected_origins={"docs/zzz"}, intent="t"),
               BenchQuery(query="off-topic", expected_origins=set(), intent="t")]
    first = signal_quality(make, queries)
    after = confidence_quality(make, queries)
    assert [round(r[2], 3) for r in first.rows] == [0.72] * 3
    assert all(r[2] != pytest.approx(0.72) and r[2] < 0.3 for r in after.rows)
    assert [r[3] for r in after.rows] == [True, False, False]  # judged against expectations
    assert after.top_correct == 1 and after.n == 3


def test_confidence_report_does_not_print_nan():
    from cortex.bench.audit import SignalQuality, render_confidence_quality
    all_right = SignalQuality(n=3, top_correct=3, distinct=2)
    assert "nan" not in render_confidence_quality(all_right)
    assert "no wrong answers" in render_confidence_quality(all_right)


def test_escalation_counts_as_needed_only_if_nothing_gets_worse():
    from cortex.bench.audit import _better
    # (relevant hits in the top k, reciprocal rank of the first one)
    assert _better((3, 1.0), (2, 1.0))        # one more hit
    assert _better((2, 1.0), (2, 0.5))        # same hits, found earlier
    assert not _better((3, 0.25), (2, 1.0))   # one more hit, but the first one demoted
    assert not _better((2, 1.0), (3, 0.5))    # found earlier, but a hit lost
    assert not _better((2, 0.5), (2, 0.5))


def test_audit_extremes_are_definitional():
    never, n = _stub_audit({"gate": NEVER_ESCALATE})
    assert never.escalated == 0 and never.wasted == 0 and never.missed == never.needed
    always, _ = _stub_audit({"gate": ALWAYS_ESCALATE})
    assert always.escalated == n and always.missed == 0
    assert always.wasted == n - always.needed
    assert never.needed == always.needed > 0
