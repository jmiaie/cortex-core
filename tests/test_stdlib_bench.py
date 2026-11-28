"""The real-text bench corpus (standard-library docstrings) and the report on
how well the gate's signal tells a right first-tier answer from a wrong one.

The corpus text depends on the Python version, so these assert ranges, not
exact numbers.
"""
import pytest

from cortex.bench import real, stdlib_docs
from cortex.bench.__main__ import build_flat_router, main as bench_main
from cortex.bench.audit import (confidence_quality, render_confidence_quality,
                                render_signal_quality, signal_quality)

_AVAILABLE = all(real.engines_available().values())
needs_engines = pytest.mark.skipif(not _AVAILABLE, reason="locus and ompa not both installed")


@pytest.fixture(scope="module")
def small():
    corpus = stdlib_docs.make_corpus(max_modules=40)
    return corpus, stdlib_docs.make_queries(corpus, seed=0)


def test_corpus_is_real_text_built_without_importing_anything(small):
    corpus, _ = small
    assert len(corpus) == 40
    assert all(item.origin == f"docs/{item.metadata['module']}" for item in corpus)
    assert sum(len(item.text) for item in corpus) > 50_000
    assert all(len(item.metadata["synopsis"].split()) >= 3 for item in corpus)
    again = stdlib_docs.make_corpus(max_modules=40)
    assert [i.text for i in again] == [i.text for i in corpus]


def test_queries_have_one_right_answer_or_none(small):
    corpus, queries = small
    labels = {q.intent for q in queries}
    assert labels == {"name", "synopsis", "words2", "body3", "off_topic"}
    origins = {item.origin for item in corpus}
    for q in queries:
        if q.intent == "off_topic":
            assert q.expected_origins == set()
        else:
            assert len(q.expected_origins) == 1 and q.expected_origins <= origins
    assert [q.query for q in stdlib_docs.make_queries(corpus, seed=0)] == [q.query for q in queries]


def test_signal_separates_right_first_tier_answers_from_wrong_ones(small):
    # The rank-only signal could only tell a one-result list from a longer
    # one, and scores well below this bar here.
    corpus, queries = small
    quality = signal_quality(lambda cfg: build_flat_router(corpus, cfg), queries)
    assert quality.n == len(queries)
    assert 0 < quality.top_correct < quality.n
    assert quality.auc > 0.75
    assert quality.distinct > 10
    stops = [stopped for stopped, _ in quality.stops.values()]
    assert stops == sorted(stops, reverse=True) and stops[0] > stops[-1]
    assert "AUC" in render_signal_quality(quality)


def test_stops_are_more_often_right_than_first_tier_answers_overall(small):
    corpus, queries = small
    quality = signal_quality(lambda cfg: build_flat_router(corpus, cfg), queries, taus=(0.6,))
    stopped, wrong = quality.stops[0.6]
    assert stopped > 0
    overall_wrong = 1 - quality.top_correct / quality.n
    assert wrong / stopped < overall_wrong


def test_confidence_after_escalation_separates_right_answers_from_wrong_ones(small):
    # Scoring origins only by which brains found them gave three or four
    # distinct confidences here and an AUC near chance.
    corpus, queries = small
    quality = confidence_quality(lambda cfg: build_flat_router(corpus, cfg), queries)
    assert quality.n == len(queries) and 0 < quality.top_correct < quality.n
    assert quality.auc > 0.75
    assert quality.distinct > 10
    assert "AUC" in render_confidence_quality(quality)


def test_cli_runs_the_stdlib_corpus_on_stub_engines(capsys, monkeypatch):
    monkeypatch.setattr(stdlib_docs, "make_corpus",
                        lambda _orig=stdlib_docs.make_corpus: _orig(max_modules=12))
    assert bench_main(["--corpus", "stdlib"]) == 0
    out = capsys.readouterr().out
    assert "standard-library docstrings" in out
    assert "escalation audit" in out and "gate signal:" in out
    assert "after escalation:" in out


@needs_engines
def test_signal_quality_on_real_engines(tmp_path, small):
    corpus, queries = small
    bench = real.RealBench(corpus, tmp_path)
    quality = signal_quality(bench.build_router, real.vault_queries(queries))
    assert quality.auc > 0.7
    assert quality.distinct > 20
    stopped, wrong = quality.stops[0.6]
    assert stopped > 0 and wrong / stopped < 1 - quality.top_correct / quality.n


# ── match strength on real text ──────────────────────────────────────────


def test_natural_queries_do_not_reuse_the_documents_wording(small):
    corpus, _ = small
    queries = stdlib_docs.make_natural_queries(corpus, seed=0)
    assert {q.intent for q in queries} == {"question", "howto", "noisy", "off_topic"}
    assert [q.query for q in stdlib_docs.make_natural_queries(corpus, seed=0)] == \
        [q.query for q in queries]
    assert [q.query for q in stdlib_docs.make_natural_queries(corpus, seed=1)] != \
        [q.query for q in queries]
    origins = {item.origin for item in corpus}
    for q in queries:
        assert (q.expected_origins == set()) == (q.intent == "off_topic")
        assert q.expected_origins <= origins
    noisy = next(q for q in queries if q.intent == "noisy")
    assert len(noisy.query.split()) == 4                   # two words from the synopsis, two strangers


def test_cli_can_ask_the_natural_queries_and_switch_match_strength_off(capsys, monkeypatch):
    monkeypatch.setattr(stdlib_docs, "make_corpus",
                        lambda _orig=stdlib_docs.make_corpus: _orig(max_modules=10))
    assert bench_main(["--corpus", "stdlib", "--queries", "natural", "--no-match-strength"]) == 0
    assert "standard-library docstrings" in capsys.readouterr().out


@needs_engines
def test_match_strength_removes_wrong_stops_and_never_adds_a_stop(tmp_path, small):
    """The property the design rests on, on real engines and real text: scaling
    the winner's margin by its strength can only lower the signal, so the
    queries that stop at a threshold are a subset of those that stopped without
    it, and the wrong ones among them are fewer. (Weighting every hit's support
    by strength looked better on the bench's own queries and was worse on
    natural ones; see `router.evidence`.)"""
    corpus, queries = small
    bench = real.RealBench(corpus, tmp_path)
    vq = real.vault_queries(queries + stdlib_docs.make_natural_queries(corpus, seed=0))

    def off(cfg):
        return bench.build_router({**cfg, "gate": {**cfg.get("gate", {}),
                                                   "use_match_strength": False}})
    with_strength = signal_quality(bench.build_router, vq)
    without = signal_quality(off, vq)
    for tau in with_strength.stops:
        stopped, wrong = with_strength.stops[tau]
        before, wrong_before = without.stops[tau]
        assert stopped <= before and wrong <= wrong_before
    assert with_strength.stops[0.6][1] < without.stops[0.6][1] or without.stops[0.6][1] == 0
    assert with_strength.auc > without.auc
    # and the signal of every single query is no higher
    by_query = {row[0]: row[2] for row in without.rows}
    assert all(row[2] <= by_query[row[0]] + 1e-12 for row in with_strength.rows)
