import time

from cortex.router.config import GateConfig
from cortex.router.gate import Gate

COMP = {"kg": {"relational": 0.95}, "locus": {"factual": 0.9}}


def _gate(**cfg):
    return Gate(GateConfig(**cfg), COMP)


def test_disabled_falls_back_to_fanout():
    p = _gate(enabled=False).plan("factual", ["locus", "kg"])
    assert p.mode == "fanout" and p.cross_reference


def test_disabled_single_fallback():
    p = _gate(enabled=False, fallback="single:locus").plan("factual", ["locus", "kg"])
    assert p.mode == "single" and p.brains == ["locus"]


def test_suspend_window_blocks_then_clears():
    g = _gate(suspend_until=time.time() + 100)
    assert not g.config.active()
    assert g.config.active(now=time.time() + 200)


def test_authoritative_intent_uses_single_brain():
    p = _gate().plan("relational", ["locus", "kg"])
    assert p.mode == "single" and p.brains == ["kg"]


def test_override_off_uses_fallback():
    p = _gate().plan("factual", ["locus", "kg"], override="off")
    assert p.mode == "fanout"


def test_escalation_thresholds():
    g = _gate(tau_low=0.1, tau_high=0.3)
    assert g.should_escalate("factual", 0.05, None)
    assert not g.should_escalate("factual", 0.20, None)
    assert not g.should_escalate("factual", 0.50, "high")  # tau_high short-circuits
    assert g.should_escalate("factual", 0.20, "high")
