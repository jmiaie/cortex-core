"""Properties of the first-tier confidence signal (`router.evidence`).

The signal it replaced was computed from RRF scores, which depend only on
rank: 0.0164 for any first tier with two or more origins, 1.0 for one. These
tests pin the properties that signal lacked.
"""
import math

import pytest

from cortex.adapters.base import Result
from cortex.router.evidence import DEFAULT_COMPETENCE, TierResult, assess, contradicted

COMP = {"a": {"factual": 0.9}, "b": {"factual": 0.8}, "weak": {"factual": 0.3}}
VAULT = {"a": "vault", "b": "vault"}  # a and b as two views of one corpus


def tier(brain, scores, *, exhaustive=False, failed=False):
    """`scores` is a list of floats (origins d0, d1, ...) or (origin, score)."""
    results = []
    for i, s in enumerate(scores):
        origin, score = s if isinstance(s, tuple) else (f"docs/d{i}", s)
        results.append(Result(id=origin, text="", score=score, origin=origin, brain=brain))
    return TierResult(brain=brain, results=results, exhaustive=exhaustive, failed=failed)


def conf(*tiers, intent="factual", lineage=None, competence=COMP, first_party=None):
    return assess(list(tiers), intent, competence, lineage, first_party=first_party).confidence


# ── one brain ────────────────────────────────────────────────────────────


def test_depends_on_scores_not_only_on_rank():
    flat = conf(tier("a", [10, 9.9, 9.8, 9.7, 9.6]))
    peaked = conf(tier("a", [10, 2.0, 1.9, 1.8, 1.7]))
    assert flat == pytest.approx(0.9 * 0.01)
    assert peaked == pytest.approx(0.9 * 0.8)


def test_widening_the_gap_raises_the_signal():
    values = [conf(tier("a", [10, second, 1, 1, 1])) for second in (9, 7, 5, 3)]
    assert values == sorted(values) and len(set(values)) == 4


def test_invariant_to_a_brains_score_scale():
    bm25 = conf(tier("a", [12.3, 11.9, 8.1, 7.9, 7.7]))
    scaled = conf(tier("a", [s * 1000 for s in (12.3, 11.9, 8.1, 7.9, 7.7)]))
    tiny = conf(tier("a", [s / 1000 for s in (12.3, 11.9, 8.1, 7.9, 7.7)]))
    assert bm25 == pytest.approx(scaled) == pytest.approx(tiny)


def test_no_results_is_zero():
    assert conf() == 0.0
    assert conf(tier("a", [], exhaustive=True)) == 0.0


def test_ties_are_zero_however_short_the_list():
    assert conf(tier("a", [2.0] * 5)) == 0.0
    assert conf(tier("a", [2.0, 2.0], exhaustive=True)) == 0.0


def test_two_near_equal_hits_are_low_even_if_both_beat_the_rest():
    # The signal is a margin over the runner-up, not over the pack.
    assert conf(tier("a", [10, 9.5, 1, 1, 1])) == pytest.approx(0.9 * 0.05)
    assert conf(tier("a", [5.0, 4.9], exhaustive=True)) == pytest.approx(0.9 * 0.02)


def test_only_match_of_a_brain_is_its_competence():
    assert conf(tier("a", [7.0], exhaustive=True)) == pytest.approx(0.9)
    assert conf(tier("weak", [7.0], exhaustive=True)) == pytest.approx(0.3)


def test_one_hit_from_a_cut_off_list_has_nothing_to_compare():
    # limit=1: the next hit could have scored just as high.
    e = assess([tier("a", [7.0])], "factual", COMP)
    assert e.confidence == 0.0 and e.runner_up == pytest.approx(0.9)


def test_chunks_of_one_document_count_once():
    chunks = [("docs/x", 9.0), ("docs/x", 8.5), ("docs/x", 8.0), ("docs/y", 3.0), ("docs/z", 2.9)]
    e = assess([tier("a", chunks)], "factual", COMP)
    assert e.origins == 3
    assert e.confidence == pytest.approx(0.9 * (1 - 3.0 / 9.0))


def test_cut_off_list_of_one_document_is_bounded_by_its_lowest_chunk():
    # Every returned chunk is from one document, and the list was cut off. A
    # document that was not returned can score at most the lowest chunk seen.
    chunks = [("docs/x", s) for s in (9.0, 8.0, 7.0, 6.0, 4.5)]
    e = assess([tier("a", chunks)], "factual", COMP)
    assert e.origins == 1
    assert e.confidence == pytest.approx(0.9 * (1 - 4.5 / 9.0))
    assert conf(tier("a", chunks, exhaustive=True)) == pytest.approx(0.9)


def test_competence_scales_the_signal():
    scores = [10, 2, 1, 1, 1]
    assert conf(tier("weak", scores)) == pytest.approx(conf(tier("a", scores)) * 0.3 / 0.9)


def test_undeclared_competence_uses_the_default():
    assert conf(tier("unknown", [4.0], exhaustive=True)) == pytest.approx(DEFAULT_COMPETENCE)
    assert conf(tier("a", [4.0], exhaustive=True), intent="unheard-of") == pytest.approx(
        DEFAULT_COMPETENCE)


def test_out_of_range_competence_is_clamped():
    assert conf(tier("a", [3.0], exhaustive=True), competence={"a": {"factual": 7.0}}) == 1.0
    assert conf(tier("a", [3.0], exhaustive=True), competence={"a": {"factual": -1.0}}) == 0.0
    assert conf(tier("a", [3.0], exhaustive=True), competence={"a": {"factual": "high"}}) == 0.0


# ── unusable scores ──────────────────────────────────────────────────────


@pytest.mark.parametrize("scores", [
    [0.0, 0.0, 0.0], [-1.0, -2.0, -3.0], [float("nan"), 1.0], [float("inf"), 1.0],
    [1e308, 1e308], [5.0, -5.0], [None, 2.0], ["x", 2.0], [10 ** 400, 1.0],
])
def test_unusable_scores_never_break_or_leave_the_unit_interval(scores):
    for exhaustive in (False, True):
        e = assess([tier("a", scores, exhaustive=exhaustive)], "factual", COMP)
        assert 0.0 <= e.confidence <= 1.0 and math.isfinite(e.confidence)


def test_scores_that_say_nothing_carry_no_support():
    # A short list is not a confident answer when its scores are unusable.
    for scores in ([0.0, 0.0], [-3.0, -4.0], [float("nan")], [None]):
        e = assess([tier("a", scores, exhaustive=True)], "factual", COMP)
        assert e.confidence == 0.0 and e.top_support == 0.0
        assert e.origins == len(scores)


def test_a_negative_or_nan_score_counts_as_no_match():
    # Exact values: treating these scores as numbers would give something else.
    assert conf(tier("a", [5.0, -5.0], exhaustive=True)) == pytest.approx(0.9)
    assert conf(tier("a", [5.0, float("nan")], exhaustive=True)) == pytest.approx(0.9)
    assert conf(tier("a", [float("inf"), 4.0, 1.0], exhaustive=True)) == pytest.approx(0.9 * 0.75)


# ── several brains ───────────────────────────────────────────────────────


def test_a_brain_over_another_corpus_never_lowers_the_signal():
    # Different lineages hold different content; returning different origins
    # is the normal case, not disagreement.
    a = tier("a", [("people/alice", 3.0)], exhaustive=True)
    other_hit = tier("weak", [("kg/alice", 1.0)], exhaustive=True)
    other_flat = tier("weak", [("kg/x", 1.0), ("kg/y", 1.0)])
    other_empty = tier("weak", [], exhaustive=True)
    alone = conf(a)
    for other in (other_hit, other_flat, other_empty):
        assert conf(a, other) == pytest.approx(alone) == pytest.approx(0.9)


def test_the_most_confident_lineage_decides():
    unsure = tier("a", [10, 9.9, 9.8, 9.7, 9.6])
    sure = tier("b", [("kg/x", 5.0)], exhaustive=True)
    e = assess([unsure, sure], "factual", COMP)
    assert e.confidence == pytest.approx(0.8) and e.top_support == pytest.approx(0.8)
    assert e.origins == 6


def test_same_lineage_brains_are_merged_not_added():
    lists = [("docs/x", 10), ("docs/y", 5), ("docs/z", 4)]
    assert conf(tier("a", lists), tier("b", lists), lineage=VAULT) == pytest.approx(conf(tier("a", lists)))


def test_same_lineage_brain_with_a_competing_top_lowers_the_signal():
    a = tier("a", [("docs/x", 10), ("docs/y", 2)], exhaustive=True)
    b = tier("b", [("docs/y", 10), ("docs/x", 2)], exhaustive=True)
    # x: 0.9 (from a). y: 0.8 (from b). Margin 0.1.
    assert conf(a, b, lineage=VAULT) == pytest.approx(0.1)
    assert conf(a, b, lineage=VAULT) < conf(a)


def test_cut_off_brain_in_the_same_lineage_bounds_the_runner_up():
    hit = tier("a", [("docs/x", 5.0)], exhaustive=True)
    cut_off = tier("b", [("docs/x", 4.0), ("docs/x", 3.0)])
    # b may hold another document scoring up to its lowest chunk: 0.8 * 3/4.
    assert conf(hit, cut_off, lineage=VAULT) == pytest.approx(0.9 - 0.6)


# ── what must not be accepted alone ──────────────────────────────────────


def _outsider(*origins):
    return lambda r: r.origin not in origins


def test_outsider_content_at_the_top_zeroes_the_signal():
    scores = [("web/page", 10), ("docs/a", 2), ("docs/b", 1)]
    e = assess([tier("a", scores)], "factual", COMP, first_party=_outsider("web/page"))
    assert e.confidence == 0.0 and e.limited_by == "trust"
    assert e.top_support - e.runner_up == pytest.approx(0.72)  # the margin is still recorded
    unchecked = assess([tier("a", scores)], "factual", COMP)
    assert unchecked.confidence == pytest.approx(0.72) and unchecked.limited_by == ""


def test_outsider_content_below_the_winner_does_not_count():
    scores = [("docs/a", 10), ("web/page", 2), ("docs/b", 1)]
    e = assess([tier("a", scores)], "factual", COMP, first_party=_outsider("web/page"))
    assert e.confidence == pytest.approx(0.72) and e.limited_by == ""


def test_outsider_tied_for_the_top_counts():
    tied_ahead = [("docs/a", 10), ("web/page", 10)]
    e = assess([tier("a", tied_ahead, exhaustive=True), tier("b", [("kg/x", 5.0)], exhaustive=True)],
               "factual", COMP, first_party=_outsider("web/page"))
    assert e.confidence == 0.0 and e.limited_by == "trust"


def test_any_outsider_chunk_taints_its_origin():
    hits = [("docs/a", 10), ("docs/a", 9)]
    seen = iter([True, False])
    e = assess([tier("a", hits, exhaustive=True)], "factual", COMP,
               first_party=lambda r: next(seen))
    assert e.confidence == 0.0 and e.limited_by == "trust"


def test_outsider_led_lineage_is_not_hidden_by_a_confident_first_party_one():
    # Each lineage's best result is at the top of what gets returned. A
    # confident first-party brain must not let another brain's outsider
    # content ride along without cross-reference.
    outsider = tier("a", [("web/page", 9.0), ("docs/a", 8.9)])
    insider = tier("b", [("kg/x", 5.0)], exhaustive=True)
    e = assess([outsider, insider], "factual", COMP, first_party=_outsider("web/page"))
    assert e.confidence == 0.0 and e.limited_by == "trust"
    assert e.top_support == pytest.approx(0.8)  # the first-party lineage's margin
    assert conf(insider) == pytest.approx(0.8)


def test_failed_first_tier_brain_zeroes_the_signal_in_any_lineage():
    hit = tier("a", [("docs/x", 5.0)], exhaustive=True)
    failed = tier("b", [], failed=True)
    for lineage in (VAULT, None):
        e = assess([hit, failed], "factual", COMP, lineage)
        assert e.confidence == 0.0 and e.limited_by == "failed"
        assert not e.exhaustive


def test_conditions_do_not_relabel_a_signal_that_was_already_zero():
    flat = [("web/page", 10), ("docs/a", 10)]
    e = assess([tier("a", flat)], "factual", COMP, first_party=_outsider("web/page"))
    assert e.confidence == 0.0 and e.limited_by == ""


def test_contradiction_zeroes_the_signal_at_any_level():
    for brain, before in (("a", 0.9), ("weak", 0.3)):
        e = assess([tier(brain, [7.0], exhaustive=True)], "factual", COMP)
        assert e.confidence == pytest.approx(before)
        zeroed = contradicted(e)
        assert zeroed.confidence == 0.0 and zeroed.limited_by == "conflict"
    nothing = assess([tier("a", [2.0, 2.0])], "factual", COMP)
    assert contradicted(nothing) is nothing
