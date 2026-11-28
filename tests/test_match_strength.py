"""Match strength: how strong a hit is in absolute terms (`fusion.strength`),
and what the gate does with it.

The properties that matter, each pinned below:

- measuring it needs only the query and the hit's text, is bounded, and says
  "unknown" (None) rather than "zero" when the query has nothing to measure;
- the gate's signal is never higher with strength than without: using it
  escalates more, never less;
- a hit whose brain does not say is not scaled, and a broken value costs a hit
  its support instead of buying it more;
- consensus does not use it (it was tried and was worse on some queries), so
  nothing a result's text says can reorder what escalation returns;
- the switches work.
"""
import random
import time

import pytest

from cortex import GateConfig, Router
from cortex.adapters.base import Brain, Result
from cortex.fusion.consensus import cross_reference
from cortex.fusion.strength import (MAX_QUERY_CHARS, MAX_TEXT_CHARS, coverage, query_terms,
                                    stem, terms)
from cortex.fusion.support import strength_of, supports
from cortex.router.evidence import TierResult, assess
from cortex.router.gate import Gate
from cortex.trust import Trust

# ── measuring it ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("word,expected", [
    ("parse", "pars"), ("parsing", "pars"), ("parser", "pars"), ("parses", "pars"),
    ("queue", "queu"), ("queues", "queu"), ("files", "fil"), ("file", "fil"),
    ("json", "json"), ("its", "its"), ("is", "is"), ("ed", "ed"),       # too short to strip
    ("sing", "sing"),                                                    # "ing" would leave 1 letter
])
def test_stemming_joins_the_common_inflections_and_leaves_short_words_alone(word, expected):
    assert stem(word) == expected


def test_a_query_is_reduced_to_its_content_terms():
    assert query_terms("How do I parse JSON files in 2024?") == {"pars", "json", "fil", "2024"}
    assert query_terms("the and of") == frozenset()                      # nothing to measure
    assert query_terms("a an of to") == frozenset()
    assert query_terms("") == frozenset() and query_terms(None) == frozenset()   # type: ignore[arg-type]


def test_coverage_is_the_share_of_query_terms_found():
    wanted = query_terms("alice acme pricing")
    assert coverage(wanted, "Alice runs engineering at Acme. Pricing sent.") == 1.0
    assert coverage(wanted, "Alice works at Globex.") == pytest.approx(1 / 3)
    assert coverage(wanted, "sourdough starter hydration") == 0.0
    assert coverage(wanted, "") == 0.0 and coverage(wanted, None) == 0.0   # type: ignore[arg-type]
    assert coverage(frozenset(), "anything at all") is None                # unknown, not zero


def test_inflections_and_case_match():
    assert coverage(query_terms("parsing"), "The PARSER reads files") == 1.0
    assert coverage(query_terms("Queues"), "a queue of jobs") == 1.0


def test_unicode_words_are_terms_and_scripts_without_spaces_just_score_low():
    assert coverage(query_terms("café résumé"), "Le café et le résumé") == 1.0
    assert coverage(query_terms("東京都"), "東京都の天気") == 0.0


def test_both_sides_are_bounded():
    big = "alpha " * 5_000_000                                  # 30 MB
    start = time.monotonic()
    assert coverage(query_terms("alpha " + "beta " * 100_000), big) == 0.5
    assert time.monotonic() - start < 1.0
    assert len(terms("x" * (MAX_TEXT_CHARS * 3), MAX_TEXT_CHARS)) == 1
    tail = "z" * 10
    assert coverage(query_terms("needle"), "pad " * (MAX_TEXT_CHARS // 4 + 10) + "needle " + tail) == 0.0
    assert coverage(query_terms("pad " * 10 + "late" * 1), "late " * 1) == pytest.approx(0.5)
    assert MAX_QUERY_CHARS == 2_000


# ── what a result and support make of it ─────────────────────────────────


def hit(origin, score, strength=None, brain="a"):
    return Result(id=origin, text="", score=score, origin=origin, brain=brain, strength=strength)


def test_a_result_has_no_strength_unless_a_brain_gives_one():
    assert Result(id="x", text="t", score=1.0, origin="x").strength is None
    from dataclasses import replace
    assert replace(hit("x", 1.0, 0.4), brain="b").strength == 0.4


@pytest.mark.parametrize("bad,factor", [(float("nan"), 0.0), (float("inf"), 0.0), ("high", 0.0),
                                        (-0.5, 0.0), (7.0, 1.0), (True, 1.0), (0.0, 0.0)])
def test_a_strength_that_is_not_a_number_in_range_never_buys_more_support(bad, factor):
    assert strength_of(hit("a", 1.0, bad)) == factor           # type: ignore[arg-type]


# ── the gate's signal ────────────────────────────────────────────────────

COMP = {"a": {"factual": 0.9}, "b": {"factual": 0.8}}


def tier(brain, rows, *, exhaustive=True, failed=False):
    return TierResult(brain=brain, failed=failed, exhaustive=exhaustive,
                      results=[hit(o, s, st, brain) for o, s, st in rows])


def signal(*tiers, use_strength=True, lineage=None):
    return assess(list(tiers), "factual", COMP, lineage, use_strength=use_strength)


def test_a_sole_match_that_shares_one_word_is_not_good_evidence():
    weak = signal(tier("a", [("docs/x", 4.0, 0.25)]))
    assert weak.confidence == pytest.approx(0.9 * 0.25) and weak.top_strength == 0.25
    assert signal(tier("a", [("docs/x", 4.0, 0.25)]), use_strength=False).confidence == pytest.approx(0.9)
    assert signal(tier("a", [("docs/x", 4.0, None)])).confidence == pytest.approx(0.9)
    assert signal(tier("a", [("docs/x", 4.0, 1.0)])).confidence == pytest.approx(0.9)


def test_only_the_winners_strength_scales_the_margin_a_weak_runner_up_does_not_help():
    # Weighting the runner-up too would make this winner look clearer; it must not.
    base = signal(tier("a", [("docs/x", 10, 1.0), ("docs/y", 9, 1.0)]))
    weak_second = signal(tier("a", [("docs/x", 10, 1.0), ("docs/y", 9, 0.1)]))
    assert weak_second.confidence == pytest.approx(base.confidence)
    assert weak_second.confidence == pytest.approx(0.9 * (1 - 0.9))


def test_the_lineage_with_the_best_scaled_margin_wins_and_evidence_names_its_strength():
    ev = signal(tier("a", [("docs/x", 10, 0.2), ("docs/y", 1, 1.0)]),
                tier("b", [("docs/z", 10, 0.9), ("docs/w", 5, 1.0)]))
    assert ev.top_strength == pytest.approx(0.9)
    assert ev.confidence == pytest.approx(0.8 * 0.5 * 0.9)


def test_strength_never_raises_the_signal_over_random_first_tiers():
    rng = random.Random(1)
    for _ in range(400):
        tiers = []
        for brain in rng.sample(["a", "b"], rng.randint(1, 2)):
            n = rng.randint(1, 5)
            rows = [(f"docs/{rng.randint(0, 6)}", rng.uniform(0.1, 20),
                     rng.choice([None, 0.0, rng.random(), 1.0, float("nan"), 3.0, "x"]))
                    for _ in range(n)]
            tiers.append(tier(brain, rows, exhaustive=rng.random() < 0.5))
        lineage = rng.choice([None, {"a": "v", "b": "v"}])
        with_strength = signal(*tiers, lineage=lineage).confidence
        without = signal(*tiers, use_strength=False, lineage=lineage).confidence
        assert with_strength <= without + 1e-12


def test_the_trust_failure_and_conflict_limits_still_zero_the_signal():
    ev = assess([tier("a", [("web/x", 4.0, 1.0)])], "factual", COMP,
                first_party=lambda r: not r.origin.startswith("web/"))
    assert ev.confidence == 0.0 and ev.limited_by == "trust"
    assert assess([tier("a", [("docs/x", 4.0, 1.0)], failed=True)], "factual", COMP).limited_by \
        == "failed"


# ── consensus ignores it ─────────────────────────────────────────────────


def test_consensus_ranking_and_confidence_do_not_depend_on_strength():
    # The brain's best-scoring hit holds half the query's words, a stuffed page
    # holds all of them: the ranking is the scores', whatever the strengths say.
    a = [hit("docs/x", 10, 0.3), hit("docs/y", 9, 0.9)]
    out = cross_reference([a], "factual", COMP)
    assert [r.origin for r in out.results] == ["docs/x", "docs/y"]
    rng = random.Random(2)
    for _ in range(300):
        scores = [(f"docs/{i}", rng.uniform(0.1, 20)) for i in range(rng.randint(1, 5))]
        plain = cross_reference([[hit(o, s, None, "a") for o, s in scores]], "factual", COMP)
        with_strengths = cross_reference(
            [[hit(o, s, rng.choice([None, 0.0, rng.random(), 1.0, float("nan")]), "a")
              for o, s in scores]], "factual", COMP)
        assert [r.origin for r in with_strengths.results] == [r.origin for r in plain.results]
        assert with_strengths.confidence == plain.confidence


def test_a_strength_whose_conversion_raises_costs_the_gate_its_support_and_nothing_else():
    class Bad:
        def __float__(self):
            raise RuntimeError("no")

    from cortex.fusion.support import clamp, usable
    assert strength_of(Result("a", "t", 1.0, "o", strength=Bad())) == 0.0
    assert clamp(Bad()) == 0.0 and usable(Bad()) == 0.0
    ev = signal(tier("a", [("docs/a", 1.0, Bad())]))
    assert ev.confidence == 0.0 and ev.top_strength == 0.0
    out = cross_reference([[Result("a", "t", 1.0, "docs/a", "a", strength=Bad())]], "factual", COMP)
    assert [r.origin for r in out.results] == ["docs/a"]


def test_support_ignores_strength_the_gate_applies_it_to_the_margin():
    rs = [hit("a", 10, 0.5), hit("b", 5, None), hit("c", 5, 1.0)]
    assert supports(rs, 0.8) == pytest.approx([0.8, 0.4, 0.4])


# ── the router measures it, and the switches ─────────────────────────────


class Lexical(Brain):
    """Returns the same two documents for any query; matches words."""
    name = "lex"
    trust = Trust.INTERNAL
    match_strength = "lexical"
    competence = {"factual": 0.9}

    def __init__(self, strength=None):
        super().__init__()
        self._strength = strength

    def search(self, query, limit=5):
        return [Result(id="docs/a", text="Alice runs engineering at Acme", score=3.0,
                       origin="docs/a", strength=self._strength),
                Result(id="docs/b", text="sourdough hydration", score=1.0, origin="docs/b")]


class Plain(Lexical):
    name = "plain"
    match_strength = ""


def recall(brain_cls, query, **gate):
    brain = brain_cls() if brain_cls is not Lexical else Lexical()
    r = Router({"lex": brain}, gate=Gate(GateConfig(cheap_tier=("lex",), authoritative={}, **gate),
                                         {"lex": dict(brain.competence)}))
    try:
        return r.recall(query)
    finally:
        r.close()


def test_the_router_measures_strength_for_a_brain_that_matches_words():
    resp = recall(Lexical, "alice acme budget forecast")
    assert [round(x.strength, 2) for x in resp.results] == [0.5, 0.0]


def test_a_brain_that_does_not_declare_it_is_not_measured_and_its_own_value_wins():
    assert [x.strength for x in recall(Plain, "alice acme").results] == [None, None]
    brain = Lexical(strength=0.8)
    r = Router({"lex": brain})
    try:
        assert r.recall("alice acme").results[0].strength == 0.8
    finally:
        r.close()


def test_a_query_with_nothing_to_measure_leaves_strength_unknown():
    assert [x.strength for x in recall(Lexical, "the of and").results] == [None, None]


def test_the_gate_escalates_on_a_weak_sole_match_and_the_switch_turns_that_off():
    class Alone(Lexical):
        def search(self, query, limit=5):
            return [Result(id="docs/a", text="Alice runs engineering", score=3.0, origin="docs/a")]

    def run(**gate):
        brain = Alone()
        other = Plain()
        r = Router({"lex": brain, "other": other},
                   gate=Gate(GateConfig(cheap_tier=("lex",), authoritative={}, **gate),
                             {"lex": dict(brain.competence), "other": dict(other.competence)}))
        try:
            return r.recall("alice quarterly budget forecast")
        finally:
            r.close()
    on, off = run(), run(use_match_strength=False)
    assert on.escalated and on.gate_signal == pytest.approx(0.9 * 0.25)
    assert on.gate_evidence["top_strength"] == 0.25
    assert not off.escalated and off.gate_signal == pytest.approx(0.9)


def test_the_gate_config_defaults_to_using_it_and_tenants_inherit_the_switch():
    assert GateConfig().use_match_strength is True
    assert GateConfig.from_dict({"use_match_strength": False}).use_match_strength is False
    from dataclasses import replace
    assert replace(GateConfig(use_match_strength=False), tau_low=0.4).use_match_strength is False


# ── compatibility with code written before match strength existed ────────


def test_a_result_subclass_with_its_own_init_still_goes_through_the_router():
    class Legacy(Result):
        def __init__(self, id, text, score, origin, brain="", metadata=None):   # no `strength`
            super().__init__(id=id, text=text, score=score, origin=origin, brain=brain,
                             metadata=metadata or {})

    class Old(Brain):
        name = "old"
        trust = Trust.INTERNAL
        competence = {"factual": 0.9}

        def search(self, query, limit=5):
            return [Legacy("a", "alice", 1.0, "docs/a")]

    r = Router({"old": Old()})
    try:
        resp = r.recall("alice")
        assert [x.origin for x in resp.results] == ["docs/a"]
        assert resp.brain_outcomes[0]["status"] == "ok"
    finally:
        r.close()


def test_a_gate_with_no_config_attribute_still_works_on_every_path():
    class OldGate:
        """The three things a gate was ever asked for."""
        competence = {"lex": {"factual": 0.9}}

        def plan(self, intent, available, override="auto"):
            return Gate(GateConfig(cheap_tier=("lex",), authoritative={}),
                        self.competence).plan(intent, available, override)

        def should_escalate(self, intent, signal, accuracy_hint=None, **_):
            return signal < 0.5

    r = Router({"lex": Lexical()}, gate=OldGate())
    try:
        resp = r.recall("alice acme")
        assert resp.gate_signal > 0 and not resp.escalated
        streamed = r.recall_streaming("alice acme")
        assert streamed.initial.gate_signal > 0
    finally:
        r.close()


def test_a_gate_config_built_positionally_before_the_switch_existed_keeps_its_meaning():
    g = GateConfig(True, "fanout_all", None, {"accuracy": 0.7}, 1.0, 0.6, ("mine",),
                   {"relational": "mine"})
    assert g.cheap_tier == ("mine",) and g.authoritative == {"relational": "mine"}
    assert g.use_match_strength is True
    with pytest.raises(TypeError):
        GateConfig(True, "fanout_all", None, {}, 1.0, 0.6, ("mine",), {}, False)  # keyword-only


def test_nothing_is_measured_when_the_gate_does_not_use_it():
    resp = recall(Lexical, "alice acme budget forecast", use_match_strength=False)
    assert [x.strength for x in resp.results] == [None, None]
    assert [x.strength for x in recall(Lexical, "alice acme budget forecast").results] == [0.5, 0.0]


@pytest.mark.parametrize("group", [
    ("parse", "parsing", "parser", "parses"), ("class", "classes"),
    ("process", "processing", "processes"), ("address", "addresses"),
    ("query", "queries"), ("policy", "policies"), ("map", "maps", "mapping", "mapped"),
    ("carry", "carried", "carries"), ("queue", "queues"), ("file", "files"),
    ("serve", "servers", "server"),
])
def test_everyday_inflections_meet(group):
    assert len({stem(w) for w in group}) == 1, [stem(w) for w in group]


def test_words_that_only_look_inflected_are_left_alone():
    for word in ("class", "status", "analysis", "bed", "sing", "its", "ed", "is"):
        assert stem(word) == word or len(word) <= 3, word


def test_coverage_of_the_reviews_example():
    assert coverage(query_terms("class process access address"),
                    "classes processes accesses addresses") == 1.0


def test_queries_that_share_a_cache_entry_share_their_terms():
    from cortex.cache import normalize_query
    a, b = "STRASSE  quarter", "Straße quarter"
    assert normalize_query(a) == normalize_query(b)
    assert query_terms(a) == query_terms(b)
    assert coverage(query_terms(a), "the Straße office") == coverage(query_terms(b),
                                                                       "the STRASSE office")


# ── what the adversarial review found ────────────────────────────────────


@pytest.mark.parametrize("query,text", [
    ("process isolation", "processes are isolated from each other"),
    ("parse", "ｐａｒｓｅ"),                       # full-width letters
    ("office", "oﬃce"),                          # a ligature
])
def test_compatibility_forms_are_folded_and_the_ate_family_meets(query, text):
    assert coverage(query_terms(query), text) == 1.0


def test_identifiers_are_one_term_splitting_them_was_measured_and_hurt():
    # Docs/BENCH.md, "Match strength": splitting snake_case and camelCase into
    # words lowered the top result after escalation on the natural-query set.
    assert coverage(query_terms("parse json"), "def parse_json(text): ...") == 0.0
    assert coverage(query_terms("parse_json"), "def parse_json(text): ...") == 1.0


def test_words_that_do_not_belong_together_still_do_not_meet():
    assert coverage(query_terms("parse json"), "pass the jason report") == 0.0
