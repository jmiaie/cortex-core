"""What the tests of agreement within a lineage do not pin (found by mutation
testing 5c6585e). Deterministic and fast.

Sections
  1  one brain returning an origin several times is one vote, the best one
  2  a brain that appears in two lists (or has no name) is one brain, or one
     brain per list when it has none: it cannot agree with itself
  3  a brain that answered with nothing usable still counts among the others
  4  the cut-off floor: the confidence of cut-off lists never exceeds what
     the full lists give, with agreement counted
"""
import pytest

from cortex.adapters.base import Result
from cortex.fusion.consensus import cross_reference

VAULT = {"a": "vault", "b": "vault", "c": "vault"}


def _r(origin, brain, score=1.0):
    return Result(id=f"{origin}#{score}", text=origin, score=score, origin=origin,
                  brain=brain, metadata={})


# ── 1 chunks ─────────────────────────────────────────────────────────────

def test_one_brain_returning_an_origin_many_times_does_not_add_up():
    comp = {"a": {"factual": 0.8}, "b": {"factual": 0.8}}
    a = [_r("x", "a", 10.0), _r("x", "a", 9.0), _r("y", "a", 5.0)]
    b = [_r("y", "b", 10.0)]
    cons = cross_reference([a, b], "factual", comp, VAULT)
    # x: a's best (0.8), b did not return it. y: b's 0.8 + half of a's 0.4.
    assert [r.origin for r in cons.results] == ["y", "x"]
    assert cons.confidence == pytest.approx(1.0 - 0.8)


def test_the_best_chunk_of_a_brain_counts_wherever_it_sits_in_its_list():
    comp = {"a": {"factual": 0.8}, "b": {"factual": 0.8}}
    a = [_r("x", "a", 5.0), _r("y", "a", 8.0), _r("x", "a", 10.0)]
    b = [_r("y", "b", 10.0)]
    cons = cross_reference([a, b], "factual", comp, VAULT)
    # x: 0.8 (its 10.0 chunk). y: 0.8 (b) + half of a's 0.64.
    assert cons.results[0].origin == "y"
    assert cons.confidence == pytest.approx((0.8 + 0.32) - 0.8)


# ── 2 one brain, two lists / no name ─────────────────────────────────────

def test_a_brain_listed_twice_cannot_agree_with_itself():
    comp = {"a": {"factual": 0.8}, "b": {"factual": 0.8}}
    lists = [[_r("x", "a", 10.0)], [_r("x", "a", 10.0)], [_r("y", "b", 10.0)]]
    cons = cross_reference(lists, "factual", comp, VAULT)
    # two brains answered; x has a's 0.8 only, y has b's 0.8 only: a tie.
    assert cons.confidence == 0.0


def test_a_brain_listed_twice_without_a_lineage_is_still_one_lineage():
    comp = {"a": {"factual": 0.8}, "b": {"factual": 0.8}}
    lists = [[_r("x", "a", 10.0)], [_r("x", "a", 10.0)], [_r("y", "b", 10.0)]]
    cons = cross_reference(lists, "factual", comp, None)
    assert cons.confidence == 0.0       # x gets no independent-lineage bonus from itself


def test_unnamed_lists_in_a_declared_lineage_are_separate_brains():
    comp = {"": {"factual": 0.8}}
    lists = [[_r("x", "", 10.0)], [_r("x", "", 10.0)], [_r("y", "", 10.0)]]
    cons = cross_reference(lists, "factual", comp, {"": "vault"})
    # three brains: x = 0.8 + half the mean of (0.8, 0); y = 0.8.
    assert cons.results[0].origin == "x"
    assert cons.confidence == pytest.approx(0.5 * 0.4)


# ── 3 an answer with no usable support still counts ──────────────────────

def test_a_brain_whose_hits_are_all_zero_still_counts_among_the_others():
    comp = {n: {"factual": 0.4} for n in "abc"}
    lists = [[_r("x", "a", 1.0)], [_r("x", "b", 1.0)], [_r("z", "c", 0.0)]]
    cons = cross_reference(lists, "factual", comp, VAULT)
    # three brains answered: x = 0.4 + half of (0.4 + 0) / 2 = 0.5; z = 0.
    assert cons.results[0].origin == "x"
    assert cons.confidence == pytest.approx(0.5)


# ── 4 the floor for cut-off lists ────────────────────────────────────────

def _floor_case():
    comp = {"a": {"factual": 0.5}, "b": {"factual": 0.5}}
    visible = [[_r("T", "a", 10.0), _r("R", "a", 8.0)],
               [_r("T", "b", 10.0), _r("S", "b", 8.0)]]
    # what the same two engines would have returned with a longer limit:
    full = [visible[0] + [_r("Y", "a", 8.0)], visible[1] + [_r("Y", "b", 8.0)]]
    return comp, visible, full


def test_floor_cases_agree_when_nothing_is_hidden():
    comp, visible, full = _floor_case()
    cons = cross_reference(full, "factual", comp, VAULT)
    assert cons.results[0].origin == "T"
    assert cons.confidence == pytest.approx(0.75 - (0.4 + 0.2))   # Y: 0.4 + half of 0.4


def test_confidence_of_cut_off_lists_never_exceeds_what_the_full_lists_give():
    comp, visible, full = _floor_case()
    cut = cross_reference(visible, "factual", comp, VAULT, cut_off={"a", "b"})
    true = cross_reference(full, "factual", comp, VAULT)
    assert cut.confidence <= true.confidence + 1e-9      # 0.35 against 0.15


def test_cut_off_confidence_is_a_lower_bound_on_random_lists():
    """Cut each brain's list at a random limit: the confidence reported never
    exceeds the one the full lists give, and is zero when the full lists put a
    different origin first. (The floor before this failed 3,025 of 20,000.)"""
    import random
    rng = random.Random(7)
    for _ in range(3000):
        brains = [f"b{i}" for i in range(rng.randint(1, 4))]
        lineage = {b: name for b in brains if (name := rng.choice(["v", "w", None]))}
        comp = {b: {"factual": rng.choice([0.3, 0.5, 0.8, 1.0])} for b in brains}
        origins = [f"o{i}" for i in range(rng.randint(2, 6))]
        full, visible, cut = [], [], set()
        for b in brains:
            chosen = rng.sample(origins, rng.randint(1, len(origins)))
            scores = sorted((rng.choice([1.0, 0.9, 0.7, 0.5, 0.2, 0.1]) for _ in chosen),
                            reverse=True)
            hits = [Result(id=f"{b}:{o}", brain=b, origin=o, text=o, score=s)
                    for o, s in zip(chosen, scores)]
            limit = rng.randint(1, len(hits))
            if limit < len(hits):
                cut.add(b)
            full.append(hits)
            visible.append(hits[:limit])
        seen = cross_reference(visible, "factual", comp, lineage, cut_off=cut)
        true = cross_reference(full, "factual", comp, lineage)
        if seen.results[0].origin == true.results[0].origin:
            assert seen.confidence <= true.confidence + 1e-9
        else:
            assert seen.confidence <= 1e-9
