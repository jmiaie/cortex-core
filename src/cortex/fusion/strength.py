"""How strong a match is in absolute terms: the share of the query's terms a
hit contains.

The gate's signal rescales each brain's scores to its own best hit, because
engines score on unrelated scales. That makes a strong sole match
and a weak one look alike: a document that merely shares one word with an
off-topic query, when it is the brain's only match, gets the brain's full
competence. A measure of the match itself, in [0, 1], is what rescaling
removes, and this is one that needs nothing from the engine.

    strength = (query terms that also occur in the hit's text) / (query terms)

A *term* is a lower-cased word of at least three characters that is not on a
short list of English function words, reduced by a crude suffix stripper so
that `parse`, `parsing` and `parser` meet. It is a heuristic and says so:

- It measures lexical overlap, so it is right for engines that match words
  (BM25, term counts, entity names) and wrong for ones that match meaning
  (embeddings), whose best hit may share no word with the query. Brains opt in
  (`Brain.match_strength = "lexical"`); semantic ones leave it off.
- It can only lower the gate's signal (strength is at most 1), never raise it,
  so using it can make the gate escalate when it would not have, and never the
  reverse. A query worded unlike the documents costs calls. It is used for the
  gate only: ranking results by it was tried and was worse on some kinds of
  query (docs/BENCH.md).
- It counts every term alike. A query with one rare word and two generic ones
  is "satisfied" by a text with the generic words, so its strength says little;
  weighting terms by how rare they are would need corpus statistics the router
  does not have.
- It is measured on the text an engine returns, and engines return different
  units (a chunk, a short excerpt), so the same document can score differently
  through two engines.
- English stop words, no stemming beyond a few common endings, no synonyms, no
  handling of languages written without spaces: such a query scores low and
  escalates. An identifier (`parse_json`, `parseJson`) is one term: splitting
  it was tried and measured worse. Case is folded the way the per-brain cache folds a query
  (`casefold`), so two queries that share a cache entry share their terms.
- Both sides are bounded (a query is cut at 2,000 characters, a hit's text at
  20,000), so the cost per result is bounded.
"""
from __future__ import annotations

import re
import unicodedata

MAX_QUERY_CHARS = 2_000
MAX_TEXT_CHARS = 20_000

# A word is a run of letters, digits and underscores, so a snake_case or
# camelCase identifier is one term. Splitting identifiers into their words was
# tried and made the answer after escalation worse (docs/BENCH.md, "Match
# strength"), so it is not done.
_WORD = re.compile(r"\w+", re.UNICODE)
# Endings taken off a word that has already lost its plural `s`. A stem keeps
# at least three letters, so short words (`bed`, `sing`, `its`) are left alone.
_SUFFIXES = ("ations", "ation", "ated", "ating", "ings", "ing", "ers", "er", "ed")
_STOP = frozenset(
    "the and for are but not you all any can had her was our has his how its who did she too "
    "with this that from have what when where which would could should about into over than "
    "then them they their there these those will been being were your yours also only some "
    "such each other more most very just tell give show does done much many".split())


def stem(word: str) -> str:
    """A word reduced so that its common inflections coincide: `parse`,
    `parsing`, `parser` and `parses` give `pars`; `class` and `classes`,
    `query` and `queries`, `map`, `maps` and `mapping` meet. Crude on purpose
    (a few English plural and verb endings, a final `e`, `y` as `i`), and it
    errs towards not matching: `used` and `use` do not meet."""
    w = word
    if w.endswith("sses"):
        w = w[:-2]                                    # classes -> class
    elif w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "i"                              # queries -> queri
    elif w.endswith("s") and len(w) > 3 and not w.endswith(("ss", "us", "is")):
        w = w[:-1]                                    # maps -> map; class, status, analysis stay
    if w.endswith("ied") and len(w) > 4:
        w = w[:-3] + "i"                              # carried -> carri
    else:
        for suffix in _SUFFIXES:
            if w.endswith(suffix) and len(w) - len(suffix) >= 3:
                w = w[:-len(suffix)]
                if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz":
                    w = w[:-1]                        # mapping -> mapp -> map
                break
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    if len(w) > 2 and w.endswith("y") and w[-2] not in "aeiou":
        w = w[:-1] + "i"                              # query -> queri
    return w


def terms(text: str, limit: int) -> frozenset[str]:
    """The stemmed terms of `text` (its first `limit` characters), with
    compatibility forms (full-width letters, ligatures) folded to plain ones."""
    text = unicodedata.normalize("NFKC", text[:limit])
    return frozenset(
        stem(w) for w in _WORD.findall(text.casefold())
        if len(w) >= 3 and w not in _STOP)


def query_terms(query: str) -> frozenset[str]:
    """The terms a hit is measured against; empty when the query has none
    (all stop words, or shorter than three characters)."""
    return terms(query if isinstance(query, str) else "", MAX_QUERY_CHARS)


def coverage(wanted: frozenset[str], text: str) -> float | None:
    """The share of `wanted` found in `text`, in [0, 1]; None when `wanted`
    is empty (nothing to measure: the strength is unknown, not zero)."""
    if not wanted:
        return None
    if not isinstance(text, str) or not text:
        return 0.0
    return len(wanted & terms(text, MAX_TEXT_CHARS)) / len(wanted)
