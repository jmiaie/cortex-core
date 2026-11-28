import pytest

from cortex.adapters.base import Result
from cortex.fusion.consensus import cross_reference, detect_conflicts, extract_claims


def _r(origin, brain, score=1.0, text="", entity=None, value=None, rel=None):
    meta = {}
    if entity:
        meta["entity"] = entity
    if value is not None:
        meta["value"] = value
    if rel:
        meta["rel"] = rel
    return Result(id=origin, text=text or origin, score=score, origin=origin,
                  brain=brain, metadata=meta)


def test_correlated_brains_do_not_outvote_authority():
    # Three brains in the same lineage agree on origin A. One independent
    # authoritative brain (high competence) is alone on origin B.
    # With sum-aggregation the three-brain coalition would dominate; with
    # lineage-aware max+log aggregation the authority should still rank above A.
    competence = {
        "v1": {"factual": 0.4}, "v2": {"factual": 0.4}, "v3": {"factual": 0.4},
        "auth": {"factual": 0.95},
    }
    lineage_of = {"v1": "vault", "v2": "vault", "v3": "vault", "auth": "auth"}
    lists = [
        [_r("origin_a", "v1")], [_r("origin_a", "v2")], [_r("origin_a", "v3")],
        [_r("origin_b", "auth")],
    ]
    cons = cross_reference(lists, "factual", competence, lineage_of=lineage_of)
    assert cons.results[0].origin == "origin_b"


def test_independent_lineages_add_bonus_for_corroboration():
    # Same origin surfaced by two INDEPENDENT lineages should outscore the
    # same origin surfaced by a single brain at equal competence.
    competence = {"a": {"factual": 0.7}, "b": {"factual": 0.7}, "lone": {"factual": 0.7}}
    lineage_of = {"a": "L1", "b": "L2", "lone": "L3"}
    lists = [
        [_r("shared", "a"), _r("shared", "b")],
        [_r("solo", "lone")],
    ]
    cons = cross_reference(lists, "factual", competence, lineage_of=lineage_of)
    assert cons.results[0].origin == "shared"


def test_extract_claims_finds_text_triples():
    triples = extract_claims("Alice works at Acme. Bob founded Beta. Carol is a researcher.")
    rels = {(e, r, v) for e, r, v in triples}
    assert ("alice", "works_at", "acme") in rels
    assert ("bob", "founded", "beta") in rels
    assert ("carol", "is_a", "researcher") in rels


def test_detect_conflicts_text_vs_text():
    by_origin = {
        "src1": [_r("src1", "a", text="Alice works at Acme.")],
        "src2": [_r("src2", "b", text="Alice works at Beta.")],
    }
    conflicts = detect_conflicts(by_origin)
    assert any(c["entity"] == "alice" and c["relation"] == "works_at"
               and set(c["values"]) == {"acme", "beta"} for c in conflicts)


def test_detect_conflicts_kg_vs_text():
    by_origin = {
        "kg/alice": [_r("kg/alice", "kg", entity="Alice", value="Acme", rel="works_at")],
        "notes/x": [_r("notes/x", "vault", text="Alice works at Hostile Corp.")],
    }
    conflicts = detect_conflicts(by_origin)
    assert conflicts and conflicts[0]["entity"] == "alice"


def test_no_conflict_when_values_agree():
    by_origin = {
        "kg/alice": [_r("kg/alice", "kg", entity="Alice", value="Acme", rel="works_at")],
        "notes/x": [_r("notes/x", "vault", text="Alice works at Acme.")],
    }
    assert detect_conflicts(by_origin) == []


def test_independent_lineages_add_a_damped_bonus_not_a_sum():
    import math

    competence = {"a": {"factual": 0.8}, "b": {"factual": 0.6}}
    lists = [[_r("x", "a"), _r("y", "a")], [_r("x", "b")]]
    independent = cross_reference(lists, "factual", competence, {"a": "A", "b": "B"})
    x = 0.8 + 0.5 * math.log(1 + 0.6)  # largest in full, the other damped
    assert independent.results[0].origin == "x"
    assert independent.confidence == pytest.approx(x - 0.8)
    # Same lineage: not a sum either. x gets a's support plus half of b's
    # (0.8 + 0.3); y, which b did not return, gets a's alone.
    correlated = cross_reference(lists, "factual", competence, {"a": "V", "b": "V"})
    assert correlated.results[0].origin == "x"
    assert correlated.confidence == pytest.approx(0.3)
    assert correlated.confidence < independent.confidence + 0.07      # and less than independent


# ── scores count, not only which brains found an origin ──────────────────

COMP = {"a": {"factual": 0.9}, "b": {"factual": 0.6}}
VAULT = {"a": "vault", "b": "vault"}


def test_origins_found_by_the_same_brains_are_ranked_by_how_they_scored():
    # Both brains return the same three origins. Scoring only by which brains
    # found them, all three tied, kept the first list's order whatever it
    # was, and reported a confidence of exactly 0.5.
    a = [_r("x", "a", 1.0), _r("y", "a", 5.0), _r("z", "a", 9.0)]  # not sorted on purpose
    b = [_r("z", "b", 9.0), _r("y", "b", 5.0), _r("x", "b", 1.0)]
    cons = cross_reference([a, b], "factual", COMP, VAULT)
    assert [r.origin for r in cons.results] == ["z", "y", "x"]
    # each origin: a's support plus half of b's
    assert cons.confidence == pytest.approx((0.9 + 0.3) * (1 - 5 / 9))


def test_a_weaker_brains_best_hit_can_outrank_an_authoritys_marginal_one():
    a = [_r("top", "a", 10.0), _r("marginal", "a", 1.0)]
    b = [_r("other", "b", 3.0)]
    cons = cross_reference([a, b], "factual", COMP, {"a": "A", "b": "B"})
    # top 0.9, other 0.6 (b's best), marginal 0.09
    assert [r.origin for r in cons.results] == ["top", "other", "marginal"]
    assert cons.confidence == pytest.approx(0.9 - 0.6)


def test_confidence_is_a_margin_in_the_unit_interval():
    assert cross_reference([], "factual", COMP).confidence == 0.0
    sole = cross_reference([[_r("x", "a", 4.0)]], "factual", COMP)
    assert sole.confidence == pytest.approx(0.9)  # nothing competes
    tied = cross_reference([[_r("x", "a", 4.0), _r("y", "a", 4.0)]], "factual", COMP)
    assert tied.confidence == 0.0
    many = {f"n{i}": {"factual": 1.0} for i in range(8)}
    agree = cross_reference([[_r("x", n, 2.0)] for n in many], "factual", many)
    assert agree.confidence == 1.0  # clamped


def test_scores_are_compared_within_a_brain_not_across_brains():
    # b scores on a much larger scale. Raw scores must not let its hit win, or
    # be picked to represent an origin both brains returned.
    a = [_r("x", "a", 0.9), _r("y", "a", 0.3)]
    b = [_r("y", "b", 500.0, text="from b"), _r("x", "b", 100.0)]
    cons = cross_reference([a, b], "factual", COMP, VAULT)
    assert [r.origin for r in cons.results] == ["x", "y"]  # 0.9 vs max(0.3, 0.6)
    assert cons.results[0].brain == "a"                    # a supports x best
    assert cons.results[1].brain == "b" and cons.results[1].text == "from b"
    assert cons.corroboration == {"x": ["a", "b"], "y": ["a", "b"]}


def test_hits_with_unusable_scores_carry_no_support_but_are_kept():
    a = [_r("x", "a", 2.0)]
    b = [_r("y", "b", 0.0), _r("z", "b", float("nan"))]
    cons = cross_reference([a, b], "factual", COMP, {"a": "A", "b": "B"})
    assert [r.origin for r in cons.results] == ["x", "y", "z"]
    assert cons.confidence == pytest.approx(0.9)


def test_results_without_a_brain_are_their_own_unit_with_default_competence():
    cons = cross_reference([[_r("x", "", 3.0)], [_r("x", "", 3.0)], [_r("y", "", 3.0)]],
                           "factual", {})
    import math
    assert cons.results[0].origin == "x"  # two anonymous lists agree
    assert cons.confidence == pytest.approx(0.5 * math.log(1 + 0.5))


# ── what the margin must not claim ───────────────────────────────────────


def test_cut_off_list_bounds_the_runner_up():
    # One result from a brain that filled a limit of one: the next hit could
    # have scored just as high. Not a confident answer.
    sole = [[_r("x", "a", 7.0)]]
    assert cross_reference(sole, "factual", COMP).confidence == pytest.approx(0.9)
    assert cross_reference(sole, "factual", COMP, cut_off={"a"}).confidence == 0.0
    # Every returned hit is one document; an unreturned one scores at most the
    # lowest hit seen (order in the list does not matter).
    chunks = [[_r("x", "a", 9.0), _r("x", "a", 4.5), _r("x", "a", 6.0)]]
    cons = cross_reference(chunks, "factual", COMP, cut_off={"a"})
    assert cons.confidence == pytest.approx(0.9 * (1 - 4.5 / 9.0))
    # A visible runner-up above that bound still decides.
    lists = [[_r("x", "a", 10.0), _r("y", "a", 8.0), _r("z", "a", 1.0)]]
    assert cross_reference(lists, "factual", COMP, cut_off={"a"}).confidence == pytest.approx(
        0.9 * 0.2)


def test_cut_off_bound_only_comes_from_the_brains_named():
    a = [_r("x", "a", 10.0)]
    b = [_r("y", "b", 5.0), _r("z", "b", 4.0)]
    lineage = {"a": "A", "b": "B"}
    # x 0.9, y 0.6, z 0.48
    assert cross_reference([a, b], "factual", COMP, lineage).confidence == pytest.approx(0.3)
    # b was cut off at 0.48: below the visible runner-up, so nothing changes.
    assert cross_reference([a, b], "factual", COMP, lineage,
                           cut_off={"b"}).confidence == pytest.approx(0.3)
    # a was cut off after its only hit: an unreturned origin could match it.
    assert cross_reference([a, b], "factual", COMP, lineage, cut_off={"a"}).confidence == 0.0


def test_top_result_contradicted_by_another_source_has_no_confidence():
    lists = [[_r("notes/a", "a", 10.0, text="Alice works at Acme."),
              _r("notes/b", "a", 2.0, text="Alice works at Beta.")]]
    cons = cross_reference(lists, "factual", COMP)
    assert cons.results[0].origin == "notes/a" and cons.conflicts
    assert cons.confidence == 0.0
    agreeing = [[_r("notes/a", "a", 10.0, text="Alice works at Acme."),
                 _r("notes/b", "a", 2.0, text="Lunch with Alice.")]]
    assert cross_reference(agreeing, "factual", COMP).confidence == pytest.approx(0.72)


def test_conflict_that_does_not_involve_the_top_result_leaves_confidence_alone():
    lists = [[_r("docs/top", "a", 10.0, text="Unrelated."),
              _r("notes/a", "a", 2.0, text="Alice works at Acme."),
              _r("notes/b", "a", 1.0, text="Alice works at Beta.")]]
    cons = cross_reference(lists, "factual", COMP)
    assert cons.conflicts and cons.confidence == pytest.approx(0.72)


def test_one_document_stating_two_things_does_not_contest_itself():
    lists = [[_r("docs/zipfile", "a", 10.0, text="This is a wrapper. This is a feature."),
              _r("docs/other", "a", 2.0, text="Unrelated.")]]
    cons = cross_reference(lists, "factual", COMP)
    assert cons.conflicts  # still reported, as before
    assert cons.confidence == pytest.approx(0.72)


# ── details the first tests did not pin ──────────────────────────────────


def test_within_a_lineage_the_order_of_the_brains_does_not_matter():
    weak_then_strong = {"a": {"factual": 0.3}, "b": {"factual": 0.95}}
    a = [_r("x", "a", 10.0), _r("y", "a", 5.0)]
    b = [_r("y", "b", 10.0), _r("x", "b", 5.0)]
    for lists in ([a, b], [b, a]):
        cons = cross_reference(lists, "factual", weak_then_strong, VAULT)
        assert [r.origin for r in cons.results] == ["y", "x"]   # b's view wins
        # y: 0.95 + half of 0.15; x: 0.475 + half of 0.3
        assert cons.confidence == pytest.approx((0.95 + 0.075) - (0.475 + 0.15))


def test_the_result_shown_for_an_origin_is_the_hit_that_supports_it_best():
    # b gives x a larger share of its own best (1.0) than a does (0.8), but a
    # is far more competent, so a's hit supports x better: 0.72 against 0.3.
    comp = {"a": {"factual": 0.9}, "b": {"factual": 0.3}}
    a = [_r("top", "a", 10.0), _r("x", "a", 8.0, text="from a")]
    b = [_r("x", "b", 4.0, text="from b")]
    cons = cross_reference([a, b], "factual", comp, VAULT)
    assert cons.results[1].origin == "x" and cons.results[1].text == "from a"
    # Equal support: the first one seen stays.
    equal = {"a": {"factual": 0.5}, "b": {"factual": 0.5}}
    cons = cross_reference([[_r("x", "a", 1.0, text="first")], [_r("x", "b", 1.0, text="second")]],
                           "factual", equal, VAULT)
    assert cons.results[0].text == "first"


def test_results_without_an_origin_are_joined_on_their_id():
    def bare(id_, brain):
        return Result(id=id_, text="", score=1.0, origin="", brain=brain)

    cons = cross_reference([[bare("doc-1", "a")], [bare("doc-1", "b")], [bare("doc-2", "b")]],
                           "factual", COMP, {"a": "A", "b": "B"})
    assert cons.corroboration == {"doc-1": ["a", "b"], "doc-2": ["b"]}
    assert cons.results[0].id == "doc-1"


def test_only_single_valued_relations_can_be_contradicted():
    from cortex.fusion.consensus import SINGLE_VALUED_RELATIONS, contradicts

    def conflict(relation, origins_by_value):
        return {"entity": "x", "relation": relation, "values": sorted(origins_by_value),
                "origins_by_value": origins_by_value}

    two_sources = {"a": ["docs/1"], "b": ["docs/2"]}
    assert contradicts(conflict("works_at", two_sources))
    assert contradicts(conflict("_unspecified", two_sources))   # a typed edge with no relation
    for many_valued in ("is_a", "founded", "invested_in"):
        assert many_valued not in SINGLE_VALUED_RELATIONS
        assert not contradicts(conflict(many_valued, two_sources))
    assert not contradicts(conflict("works_at", {"a": ["docs/1"], "b": ["docs/1"]}))  # one document

    lists = [[_r("docs/a", "a", 10.0, text="Path is a junction."),
              _r("docs/b", "a", 2.0, text="Path is a mount.")]]
    cons = cross_reference(lists, "factual", COMP)
    assert cons.conflicts and cons.confidence == pytest.approx(0.72)


def test_claim_extraction_is_linear_on_hostile_text():
    """A run like "a.a.a." made the name pattern quadratic: a 16 KB passage held
    every thread for about five seconds. The text is written by whoever can
    write into a store, so the time must not depend on it."""
    import time

    from cortex.fusion.consensus import MAX_CLAIM_TEXT, extract_claims
    for text in ("a." * 8000, "a-" * 40000, "a" + " " * 100_000, "word " * 20_000,
                 "." * 100_000, "x " + "works at " * 5000,
                 ("a.b-c_" * 3000) + " is a " + "z" * 5000):
        started = time.perf_counter()
        extract_claims(text)
        assert time.perf_counter() - started < 0.5, (text[:12], len(text))
    # and ordinary text still yields its claims
    assert extract_claims("Alice works at Acme. Bob is a founder.") == [
        ("alice", "works_at", "acme"), ("bob", "is_a", "founder")]
    assert extract_claims("x" * (MAX_CLAIM_TEXT + 10) + " Alice works at Acme") == []


# ── agreement within a lineage ───────────────────────────────────────────


def test_a_document_both_engines_rank_highly_beats_one_only_the_stronger_engine_likes():
    # Before, the top result was always the more competent engine's own top hit.
    comp = {"a": {"factual": 0.9}, "b": {"factual": 0.85}}
    a = [_r("solo", "a", 10.0), _r("both", "a", 9.5)]
    b = [_r("both", "b", 10.0), _r("other", "b", 4.0)]
    cons = cross_reference([a, b], "factual", comp, VAULT)
    # solo: 0.9 alone. both: 0.855 from a, 0.85 from b -> 0.855 + 0.425
    assert [r.origin for r in cons.results][:2] == ["both", "solo"]
    assert cons.confidence == pytest.approx((0.855 + 0.425) - 0.9)


def test_a_document_one_engine_alone_finds_still_wins_when_it_is_clearly_best():
    comp = {"a": {"factual": 0.9}, "b": {"factual": 0.85}}
    a = [_r("solo", "a", 10.0), _r("both", "a", 2.0)]
    b = [_r("both", "b", 3.0), _r("other", "b", 10.0)]
    cons = cross_reference([a, b], "factual", comp, VAULT)
    assert cons.results[0].origin == "solo"            # 0.9 against 0.255 + 0.09


def test_agreement_changes_nothing_across_lineages_without_one_or_with_one_brain():
    from cortex.fusion import consensus
    comp = {"a": {"factual": 0.9}, "b": {"factual": 0.85}}
    a = [_r("x", "a", 10.0), _r("y", "a", 9.0)]
    b = [_r("y", "b", 10.0), _r("x", "b", 4.0)]
    for lineage in ({"a": "A", "b": "B"}, None, {}):
        now = cross_reference([a, b], "factual", comp, lineage)
        old = consensus.LINEAGE_AGREEMENT
        consensus.LINEAGE_AGREEMENT = 0.0
        try:
            before = cross_reference([a, b], "factual", comp, lineage)
        finally:
            consensus.LINEAGE_AGREEMENT = old
        assert [r.origin for r in now.results] == [r.origin for r in before.results]
        assert now.confidence == before.confidence
    alone = cross_reference([a], "factual", comp, VAULT)
    assert alone.confidence == pytest.approx(0.9 * (1 - 0.9))


def test_a_brain_that_returned_nothing_does_not_count_among_the_others():
    comp = {"a": {"factual": 0.9}, "b": {"factual": 0.85}}
    a = [_r("x", "a", 10.0), _r("y", "a", 5.0)]
    with_empty = cross_reference([a, []], "factual", comp, VAULT)
    alone = cross_reference([a], "factual", comp, VAULT)
    assert with_empty.confidence == alone.confidence


def test_three_engines_in_one_lineage_share_the_bonus_between_the_other_two():
    comp = {n: {"factual": 0.9} for n in "abc"}
    lineage = {n: "vault" for n in "abc"}
    lists = [[_r("x", "a", 1.0)], [_r("x", "b", 1.0)], [_r("y", "c", 1.0)]]
    cons = cross_reference(lists, "factual", comp, lineage)
    # x: 0.9 + half the mean of (0.9, 0); y: 0.9 + half the mean of (0, 0)
    assert cons.results[0].origin == "x"
    assert cons.confidence == pytest.approx(0.5 * 0.45)


def test_the_confidence_stays_in_the_unit_interval_with_agreement():
    comp = {n: {"factual": 1.0} for n in "abcd"}
    lineage = {n: "vault" for n in "abcd"}
    lists = [[_r("x", n, 1.0)] for n in "abcd"]
    assert cross_reference(lists, "factual", comp, lineage).confidence == 1.0   # 1.5, clamped
