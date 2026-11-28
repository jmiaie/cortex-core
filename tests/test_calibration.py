import random

from cortex import LogisticCalibrator, Router
from cortex.adapters.locus import LocusBrain
from cortex.calibration import IdentityCalibrator


def test_identity_clamps_to_unit_interval():
    c = IdentityCalibrator()
    assert c.transform(0.5) == 0.5
    assert c.transform(-1.0) == 0.0
    assert c.transform(2.0) == 1.0


def test_logistic_defaults_are_monotone():
    c = LogisticCalibrator()
    assert c.transform(0.0) < c.transform(0.5) < c.transform(1.0)
    assert 0.0 <= c.transform(0.0) <= c.transform(1.0) <= 1.0


def test_logistic_fit_separates_classes():
    # Synthetic: positives concentrated near raw=0.8, negatives near raw=0.2.
    rng = random.Random(0)
    samples = [(max(0.0, min(1.0, 0.8 + rng.gauss(0, 0.05))), True) for _ in range(200)]
    samples += [(max(0.0, min(1.0, 0.2 + rng.gauss(0, 0.05))), False) for _ in range(200)]
    c = LogisticCalibrator.fit(samples)
    assert c.transform(0.8) > 0.7
    assert c.transform(0.2) < 0.3


def test_router_exposes_both_raw_and_calibrated_confidence():
    r = Router({"locus": LocusBrain()}, calibrator=LogisticCalibrator())
    resp = r.recall("Alice", gate="force_fanout")
    assert 0.0 <= resp.raw_confidence <= 1.0
    assert 0.0 <= resp.confidence <= 1.0
    # With a non-identity calibrator the two will generally differ.
    assert resp.confidence != resp.raw_confidence or resp.raw_confidence in (0.0, 1.0)
    r.close()
