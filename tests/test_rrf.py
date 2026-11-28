from cortex.adapters.base import Result
from cortex.fusion.rrf import rrf


def _r(id_, origin, score, brain):
    return Result(id=id_, text=id_, score=score, origin=origin, brain=brain)


def test_rrf_rewards_independent_agreement():
    a = [_r("1", "shared", 1.0, "x"), _r("2", "onlyA", 0.9, "x")]
    b = [_r("3", "shared", 0.5, "y"), _r("4", "onlyB", 0.4, "y")]
    fused = rrf([a, b])
    assert fused[0].origin == "shared"
    assert set(fused[0].metadata["brains"]) == {"x", "y"}


def test_rrf_dedups_by_origin():
    a = [_r("1", "same", 1.0, "x")]
    b = [_r("2", "same", 0.2, "y")]
    fused = rrf([a, b])
    assert len(fused) == 1
