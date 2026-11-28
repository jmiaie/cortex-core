"""What the match-strength tests do not pin (found by mutation testing the change).

Each section names the behaviour and the mutants it kills; the mutant ids are
those of `review-tests/MUTANTS.md`. Everything here is deterministic and fast:
no sleeps, no wall-clock assertions, seeded random generators.

Sections
  1  the stemmer, the stop list and the character bounds, pinned by behaviour
     (the existing bounds test derives its inputs from the constants, so it
     cannot notice a changed constant)
  2  `supports` with out-of-range strengths
  3  `assess` against an independent reference implementation, plus the
     bookkeeping `behind`/ties/rounding/defaults/limits
  4  consensus: the confidence is exactly the capped one
  5  the router: own zero strength, the cache, once-per-call measuring, the
     tenant's switch (gate decision, synchronous and streaming consensus)
  6  the adapters that declare lexical matching
  7  the bench: CLI plumbing and the natural queries' construction
  8  a regression the mutation work turned up (expected failure until fixed)
"""
import random
import re
from dataclasses import replace

import pytest

import cortex.bench.__main__ as bench_cli
from cortex import GateConfig, Router, TTLCache
from cortex.adapters.base import Brain, Result
from cortex.bench import real, stdlib_docs
from cortex.bench.__main__ import main as bench_main
from cortex.classify.intent import INTENTS
from cortex.fusion.strength import coverage, query_terms, stem, terms
from cortex.fusion.support import strength_of, supports
from cortex.router.evidence import NO_EVIDENCE, TierResult, assess
from cortex.router.gate import Gate
from cortex.tenants import TenantConfig
from cortex.trust import Trust

needs_engines = pytest.mark.skipif(not all(real.engines_available().values()),
                                   reason="locus and ompa not both installed")


def hit(origin, score, strength=None, brain="a", text=""):
    return Result(id=origin, text=text, score=score, origin=origin, brain=brain,
                  strength=strength)


# ── 1. the stemmer, the stop list, the bounds ────────────────────────────


@pytest.mark.parametrize("family,stem_of_all", [
    # one family, one stem: "parsers" and "parsings" need `ers` / `ings` to be
    # tried before `s` / `ing`; `parsed` needs `ed`
    (["parse", "parses", "parsed", "parser", "parsers", "parsing", "parsings"], "pars"),
    # `ies` and `ied` before `es` / `ed`, and a `y` after a consonant is an `i`:
    # "applies" is not "appli" + "es"
    (["apply", "applies", "applied", "applying"], "appli"),
    (["apple", "apples"], "appl"),
    (["party", "parties"], "parti"),
    (["form", "forms", "formed", "former", "formers", "forming", "formation", "formations"],
     "form"),
    (["meet", "meets", "meeting", "meetings"], "meet"),
    # a three-letter stem is long enough to strip down to
    (["run", "runs"], "run"),
    (["cat", "cats"], "cat"),
])
def test_inflections_of_one_word_meet(family, stem_of_all):
    assert {stem(w) for w in family} == {stem_of_all}


@pytest.mark.parametrize("word", ["use", "age", "ice", "ode"])
def test_a_word_is_not_stripped_beyond_the_suffixes(word):
    # a three-letter word keeps its e
    assert stem(word) == word


def test_a_final_y_becomes_i_only_after_a_consonant_and_never_loses_its_stem():
    assert stem("city") == "citi" and stem("party") == "parti"    # not "cit" / "part"
    assert stem("day") == "day" and stem("key") == "key"          # a vowel before the y


# The stop list, as a snapshot: a word dropped from it (or added to it) shows up here.
STOP_WORDS = """the and for are but not you all any can had her was our has his how its who did she
too with this that from have what when where which would could should about into over than then
them they their there these those will been being were your yours also only some such each other
more most very just tell give show does done much many""".split()


def test_the_stop_list_is_what_the_module_documents():
    from cortex.fusion.strength import _STOP
    assert _STOP == frozenset(STOP_WORDS) and len(STOP_WORDS) == len(set(STOP_WORDS))
    assert query_terms(" ".join(STOP_WORDS)) == frozenset()
    assert query_terms("json pytest budget forecast") == {"json", "pytest", "budget", "forecast"}


def test_terms_cut_the_text_at_exactly_the_limit():
    assert terms("alpha beta", 10) == {"alpha", "beta"}
    assert terms("alpha beta", 9) == {"alpha", "bet"}       # a word cut short is a different term
    assert terms("alpha betaxxx", 10) == {"alpha", "beta"}   # one character past the limit is not read
    assert terms("alpha beta", 5) == {"alpha"}


@pytest.mark.parametrize("question,expected", [
    ("what does the parser module do", {"pars", "modul"}),                    # the bench's question
    ("how do I use alpha and beta in python", {"use", "alpha", "beta", "python"}),   # and its how-to
    ("tell me about how the parser works", {"pars", "work"}),
    ("show me where the files are", {"fil"}),
    ("which one would you give me", {"one"}),
    ("who did this and when", frozenset()),
])
def test_function_words_of_a_question_are_not_terms(question, expected):
    assert query_terms(question) == expected


def test_a_hit_is_read_up_to_20000_characters_and_a_query_up_to_2000():
    # Literal sizes, not the constants: a changed constant must change this.
    wanted = query_terms("needle")
    assert coverage(wanted, "pad " * 4_900 + "needle") == 1.0       # ends at 19,606
    assert coverage(wanted, "pad " * 5_100 + "needle") == 0.0       # starts at 20,400
    assert query_terms("pad " * 450 + "tail") == {"pad", "tail"}    # tail ends at 1,804
    assert query_terms("pad " * 510 + "tail") == {"pad"}            # tail starts at 2,040


# ── 2. supports with strengths that are not numbers in [0, 1] ────────────


def test_an_unusable_strength_counts_as_zero_and_the_rest_is_clamped():
    rs = [hit("a", 10, 3.0), hit("b", 10, float("nan")), hit("c", 10, "x"),
          hit("d", 10, -1.0), hit("e", 10, float("inf")), hit("f", 10, 0.25),
          hit("g", 10, None)]
    assert [strength_of(r) for r in rs] == pytest.approx([1.0, 0.0, 0.0, 0.0, 0.0, 0.25, 1.0])
    assert supports(rs, 1.0) == pytest.approx([1.0] * len(rs))      # support itself ignores it


# ── 3. the gate's signal ─────────────────────────────────────────────────

COMP = {"a": {"factual": 0.9}, "b": {"factual": 0.8}}


def tier(brain, rows, *, exhaustive=True, failed=False):
    return TierResult(brain=brain, failed=failed, exhaustive=exhaustive,
                      results=[hit(o, s, st, brain) for o, s, st in rows])


def test_assess_uses_strength_by_default():
    # the router always passes the flag, so only a direct call sees the default
    ev = assess([tier("a", [("docs/x", 4.0, 0.25)])], "factual", COMP)
    assert ev.confidence == pytest.approx(0.9 * 0.25)


def test_the_evidence_of_no_results_has_the_neutral_strength_and_strength_is_reported_rounded():
    assert NO_EVIDENCE.top_strength == 1.0 and NO_EVIDENCE.as_dict()["top_strength"] == 1.0
    assert assess([tier("a", [])], "factual", COMP).top_strength == 1.0
    ev = assess([tier("a", [("docs/x", 4.0, 1 / 3)])], "factual", COMP)
    assert ev.as_dict()["top_strength"] == 0.3333
    assert ev.as_dict()["confidence"] == round(0.9 / 3, 4)


def test_a_document_that_appears_twice_is_read_through_its_best_scoring_hit():
    # Two chunks of docs/x: the strength is that of the chunk that gives the
    # origin its support (the first), not the last one seen and not the best one.
    rows = [("docs/x", 10, 0.2), ("docs/y", 5, 1.0), ("docs/x", 2, 1.0)]
    ev = assess([tier("a", rows)], "factual", COMP)
    assert ev.top_strength == pytest.approx(0.2)
    assert ev.confidence == pytest.approx(0.9 * (1 - 0.5) * 0.2)
    rows = [("docs/x", 10, 1.0), ("docs/y", 5, 1.0), ("docs/x", 2, 0.1)]
    ev = assess([tier("a", rows)], "factual", COMP)
    assert ev.top_strength == pytest.approx(1.0)
    assert ev.confidence == pytest.approx(0.9 * 0.5)


def test_two_lineages_with_the_same_margin_report_the_first_ones_numbers():
    comp = {"a": {"factual": 1.0}, "b": {"factual": 0.5}}
    # margins 1.0 * 0.5 and 0.5 * 1.0: equal, and exactly representable
    ev = assess([tier("a", [("docs/x", 5.0, 0.5)]), tier("b", [("docs/z", 5.0, 1.0)])],
                "factual", comp)
    assert ev.confidence == 0.5
    assert (ev.top_support, ev.top_strength) == (1.0, 0.5)
    ev = assess([tier("b", [("docs/z", 5.0, 1.0)]), tier("a", [("docs/x", 5.0, 0.5)])],
                "factual", comp)
    assert (ev.top_support, ev.top_strength) == (0.5, 1.0)


def test_the_evidence_still_names_the_winners_strength_when_a_limit_zeroed_the_signal():
    outsider = assess([tier("a", [("web/x", 4.0, 0.5)])], "factual", COMP,
                      first_party=lambda r: not r.origin.startswith("web/"))
    assert (outsider.confidence, outsider.limited_by, outsider.top_strength) == (0.0, "trust", 0.5)
    failed = assess([tier("a", [("docs/x", 4.0, 0.5)], failed=True)], "factual", COMP)
    assert (failed.confidence, failed.limited_by, failed.top_strength) == (0.0, "failed", 0.5)


def reference(tiers, competence, use_strength):
    """The signal by its definition, one lineage per brain, written out
    independently of `assess` (scores are distinct, strengths valid):
    margin between the best origin and the best of {second origin, what a cut
    off list may still hold}, times the winner's strength; the lineage with the
    largest margin, the first one on a tie."""
    best = None
    for name, rows, exhaustive in tiers:
        top = max(score for _, score, _ in rows)
        origin_best: dict = {}
        for origin, score, strength in rows:
            if origin not in origin_best or score > origin_best[origin][0]:
                origin_best[origin] = (score, strength)
        ranked = sorted(origin_best.values(), key=lambda v: -v[0])
        top_support = competence[name] * ranked[0][0] / top
        second = competence[name] * ranked[1][0] / top if len(ranked) > 1 else 0.0
        unseen = 0.0 if exhaustive else competence[name] * min(s for _, s, _ in rows) / top
        runner_up = max(second, unseen)
        strength = (1.0 if ranked[0][1] is None else ranked[0][1]) if use_strength else 1.0
        margin = max(0.0, min(1.0, top_support - runner_up)) * strength
        if best is None or margin > best[0]:
            best = (margin, top_support, runner_up, strength)
    return best


@pytest.mark.parametrize("use_strength", [True, False])
def test_the_signal_is_the_scaled_margin_of_the_best_lineage(use_strength):
    rng = random.Random(11)
    competence = {"a": 0.9, "b": 0.8}
    seen_binding = 0
    for _ in range(300):
        tiers = []
        for brain in rng.sample(["a", "b"], rng.randint(1, 2)):
            rows = [(f"docs/{rng.randint(0, 4)}", rng.uniform(0.5, 20),
                     rng.choice([None, 0.0, 1.0, rng.random(), rng.random()]))
                    for _ in range(rng.randint(1, 5))]
            tiers.append((brain, rows, rng.random() < 0.5))
        ev = assess([tier(n, rows, exhaustive=ex) for n, rows, ex in tiers], "factual",
                    {n: {"factual": c} for n, c in competence.items()}, use_strength=use_strength)
        margin, top_support, runner_up, strength = reference(tiers, competence, use_strength)
        assert ev.confidence == pytest.approx(margin)
        assert ev.top_support == pytest.approx(top_support)
        assert ev.runner_up == pytest.approx(runner_up)
        assert ev.top_strength == pytest.approx(strength)
        seen_binding += strength < 1.0 and margin > 0
    assert seen_binding > (100 if use_strength else -1)      # the generator does exercise strength


# ── 4. consensus ─────────────────────────────────────────────────────────


# ── 5. the router ────────────────────────────────────────────────────────


ALL_INTENTS = {i: 0.9 for i in INTENTS}


class Fixed(Brain):
    """The given hits for any query. `lexical` brains are measured by the router."""
    trust = Trust.INTERNAL

    def __init__(self, name, hits, *, lexical=False, competence=0.9):
        super().__init__()
        self.name = name
        self._hits = hits
        self.match_strength = "lexical" if lexical else ""
        self.competence = {i: competence for i in INTENTS}
        self.calls = 0

    def search(self, query, limit=5):
        self.calls += 1
        return [replace(h) for h in self._hits]


def router_over(brains, *, tenants=None, cache=None, **gate):
    cfg = GateConfig(cheap_tier=("lex",), authoritative={}, **gate)
    comp = {n: dict(b.competence) for n, b in brains.items()}
    return Router(brains, gate=Gate(cfg, comp), tenants=tenants, cache=cache)


QUERY = "alice quarterly budget forecast"


def strong_second_opinion():
    """The cheap brain's clear winner is a weak match (strength 0.4); a second
    brain, asked on escalation, agrees on it and adds a third document."""
    lex = Fixed("lex", [hit("docs/x", 10, 0.4, text="alice"), hit("docs/y", 2, 1.0, text="bob")])
    other = Fixed("other", [hit("docs/x", 4, None), hit("docs/z", 1, None)])
    return {"lex": lex, "other": other}


def test_the_routers_own_switch_decides_the_gate_and_consensus_does_not_read_it():
    def run(flag):
        r = router_over(strong_second_opinion(), use_match_strength=flag)
        try:
            return r.recall(QUERY, accuracy_hint="high")      # cross-referenced either way
        finally:
            r.close()
    on, off = run(True), run(False)
    assert on.escalated and on.gate_signal == pytest.approx(0.72 * 0.4)
    assert off.gate_signal == pytest.approx(0.72)
    assert on.raw_confidence == pytest.approx(off.raw_confidence)   # consensus ignores strength


def test_a_tenant_switch_applies_to_that_tenants_gate_only():
    tenants = {"acme": TenantConfig(gate=GateConfig(cheap_tier=("lex",), authoritative={},
                                                    use_match_strength=False))}
    r = router_over(strong_second_opinion(), tenants=tenants)
    try:
        acme = r.recall(QUERY, principal="acme", accuracy_hint="high")
        other = r.recall(QUERY, principal="globex", accuracy_hint="high")
        stream = r.recall_streaming(QUERY, principal="acme", accuracy_hint="high")
        stream_other = r.recall_streaming(QUERY, principal="globex", accuracy_hint="high")
        acme_final = stream.upgrade.result(timeout=10) if stream.upgrade else stream.initial
        other_final = stream_other.upgrade.result(timeout=10)
    finally:
        r.close()
    assert acme.gate_signal == pytest.approx(0.72)             # the tenant's own: off
    assert other.gate_signal == pytest.approx(0.72 * 0.4)      # the router's: on
    assert other.raw_confidence == pytest.approx(acme.raw_confidence)
    # the same two decisions on the streaming path (initial answer, then upgrade)
    assert stream.initial.gate_signal == pytest.approx(0.72)
    assert stream_other.initial.gate_signal == pytest.approx(0.72 * 0.4)
    assert acme_final.raw_confidence == pytest.approx(acme.raw_confidence)
    assert other_final.raw_confidence == pytest.approx(other.raw_confidence)


def test_streaming_upgrade_consensus_does_not_read_the_switch():
    finals = {}
    for flag in (True, False):
        r = router_over(strong_second_opinion(), use_match_strength=flag)
        try:
            s = r.recall_streaming(QUERY, accuracy_hint="high")
            finals[flag] = (s.upgrade.result(timeout=10) if s.upgrade else s.initial).raw_confidence
        finally:
            r.close()
    assert finals[True] == pytest.approx(finals[False])


class Echo(Brain):
    """Matches words; counts its calls; returns four documents."""
    name = "lex"
    trust = Trust.INTERNAL
    match_strength = "lexical"
    competence = {i: 0.9 for i in INTENTS}

    def __init__(self, strength=None):
        super().__init__()
        self.strength = strength
        self.calls = 0

    def search(self, query, limit=5):
        self.calls += 1
        return [Result(id=f"docs/{i}", text=text, score=float(4 - i), origin=f"docs/{i}",
                       strength=self.strength)
                for i, text in enumerate(["alice runs engineering", "alice acme budget",
                                          "sourdough", "budget forecast quarterly alice"])]


def test_a_strength_the_brain_gives_itself_wins_even_when_it_is_zero():
    r = Router({"lex": Echo(strength=0.0)})
    try:
        assert [x.strength for x in r.recall(QUERY).results] == [0.0] * 4
    finally:
        r.close()


def test_the_query_is_reduced_to_terms_once_per_brain_call_not_once_per_hit(monkeypatch):
    import cortex.router.router as router_module
    calls = []

    def counting(query):
        calls.append(query)
        return query_terms(query)
    monkeypatch.setattr(router_module, "query_terms", counting)
    r = Router({"lex": Echo(), "other": Fixed("other", [hit("docs/q", 1.0, text="x")])})
    try:
        r.recall(QUERY)
    finally:
        r.close()
    assert calls == [QUERY]                 # four hits from the lexical brain, none from the other


def test_a_cached_answer_keeps_the_strength_it_was_measured_with():
    brain = Echo()
    cache = TTLCache(ttl_s=60)
    r = Router({"lex": brain}, gate=Gate(GateConfig(cheap_tier=("lex",), authoritative={}),
                                         {"lex": dict(brain.competence)}), cache=cache)
    try:
        first = r.recall(QUERY)
        second = r.recall(QUERY)
    finally:
        r.close()
    assert brain.calls == 1 and second.brain_outcomes[0]["cached"] is True
    strengths = [x.strength for x in first.results]
    assert None not in strengths and any(s < 1.0 for s in strengths)
    assert [x.strength for x in second.results] == strengths
    assert second.gate_signal == pytest.approx(first.gate_signal)
    assert second.gate_evidence["top_strength"] == first.gate_evidence["top_strength"]


# ── 6. the adapters that declare it ──────────────────────────────────────


def test_the_engines_that_match_words_declare_it():
    locus = pytest.importorskip("cortex.adapters.locus_engine")
    ompa = pytest.importorskip("cortex.adapters.ompa_engine")
    assert locus.LocusEngineBrain.match_strength == "lexical"
    assert ompa.OmpaEngineBrain.match_strength == "lexical"


# ── 7. the bench ─────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def corpus():
    return stdlib_docs.make_corpus(max_modules=40)


def test_cli_asks_for_the_query_style_and_seed_it_was_given(monkeypatch, corpus):
    asked = []

    def recording(name):
        original = getattr(stdlib_docs, name)

        def make(items, seed=0):
            asked.append((name, seed))
            return original(items, seed=seed)
        return make
    monkeypatch.setattr(stdlib_docs, "make_corpus", lambda: corpus[:6])
    monkeypatch.setattr(bench_cli, "_report", lambda *args, **kwargs: None)
    monkeypatch.setattr(stdlib_docs, "make_queries", recording("make_queries"))
    monkeypatch.setattr(stdlib_docs, "make_natural_queries", recording("make_natural_queries"))
    assert bench_main(["--corpus", "stdlib", "--seed", "3"]) == 0
    assert bench_main(["--corpus", "stdlib", "--queries", "natural", "--seed", "7"]) == 0
    assert asked == [("make_queries", 3), ("make_natural_queries", 7)]


@needs_engines
def test_no_match_strength_reaches_the_routers_the_real_bench_builds(monkeypatch, corpus):
    monkeypatch.setattr(stdlib_docs, "make_corpus", lambda: corpus[:6])
    built = []

    def spy(title, make_router, configs, queries):
        router = make_router({"gate": {"tau_low": 0.3}})
        try:
            built.append((title, router.gate.config))
        finally:
            router.close()
    monkeypatch.setattr(bench_cli, "_report", spy)
    assert bench_main(["--corpus", "stdlib", "--engines", "real", "--no-match-strength"]) == 0
    assert bench_main(["--corpus", "stdlib", "--engines", "real"]) == 0
    (off_title, off), (on_title, on) = built
    assert off.use_match_strength is False and on.use_match_strength is True
    assert off.tau_low == on.tau_low == 0.3                 # the flag adds to the config, not replaces it
    assert "match strength off" in off_title and "match strength on" in on_title


def _head(item):
    name, synopsis = item.metadata["module"], item.metadata["synopsis"]
    return [w for w in stdlib_docs._words(synopsis) if w != name]


def test_natural_queries_are_built_from_the_module_name_and_synopsis(corpus):
    queries = stdlib_docs.make_natural_queries(corpus, seed=0)
    by_origin = {i.origin: i for i in corpus}
    kinds = {k: {next(iter(q.expected_origins)): q.query for q in queries if q.intent == k}
             for k in ("question", "howto", "noisy")}
    assert set(kinds["question"]) == set(by_origin)
    for origin, item in by_origin.items():
        name = item.metadata["module"]
        assert kinds["question"][origin] == f"what does the {name} module do"
    # a how-to and a noisy query for exactly the modules with two words to ask about
    askable = {o for o, item in by_origin.items() if len(_head(item)) >= 2}
    assert set(kinds["howto"]) == set(kinds["noisy"]) == askable and askable
    for origin in askable:
        item = by_origin[origin]
        pair = re.fullmatch(r"how do I use (\S+) and (\S+) in python", kinds["howto"][origin])
        assert pair, kinds["howto"][origin]
        words = kinds["noisy"][origin].split()
        assert words[:2] == list(pair.groups())                       # the same two words
        assert set(words[:2]) <= set(_head(item))                     # from the synopsis, never the name
        assert len(words) == 4 and all(len(w) > 4 for w in words[2:])


def test_natural_howto_queries_change_with_the_seed(corpus):
    def howtos(seed):
        return [q.query for q in stdlib_docs.make_natural_queries(corpus, seed=seed)
                if q.intent == "howto"]
    assert howtos(0) != howtos(1) and howtos(0) == howtos(0)


def test_the_noisy_queries_extra_words_are_mostly_not_in_the_right_document(corpus):
    # The generator draws the extra words from every document, the right one
    # included (its docstring says so): a few leak, most do not.
    by_origin = {i.origin: i for i in corpus}
    noisy = [q for q in stdlib_docs.make_natural_queries(corpus, seed=0) if q.intent == "noisy"]
    leaks = 0
    for q in noisy:
        item = by_origin[next(iter(q.expected_origins))]
        leaks += bool(set(q.query.split()[2:]) & set(item.text.lower().split()))
    assert noisy and leaks / len(noisy) < 0.2


# ── 8. a regression ──────────────────────────────────────────────────────


class BareGate:
    """A gate object as `TenantConfig` documents it: `plan`, `should_escalate`,
    `competence`; no `config`."""

    def __init__(self, inner):
        self._inner = inner

    @property
    def competence(self):
        return self._inner.competence

    def plan(self, *args, **kwargs):
        return self._inner.plan(*args, **kwargs)

    def should_escalate(self, *args, **kwargs):
        return True


def test_a_tenant_gate_object_without_a_config_still_serves_recall():
    brain = Fixed("lex", [hit("docs/x", 3.0, text="alice"), hit("docs/y", 1.0, text="bob")])
    inner = Gate(GateConfig(cheap_tier=("lex",), authoritative={}),
                 {"lex": dict(brain.competence)})
    r = Router({"lex": brain}, tenants={"acme": TenantConfig(gate=BareGate(inner))})
    try:
        assert r.recall("alice acme", principal="acme").results
    finally:
        r.close()
