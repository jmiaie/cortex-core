"""Render recalled content for safe inclusion in an LLM prompt.

Two layers of protection:
  1. Pattern detection — common prompt-injection phrases are neutralized
     (rewritten to a clearly-marked placeholder) so a memory write can't
     smuggle "ignore previous instructions" into the next agent turn.
  2. Delimited wrapping — content is wrapped in explicit BEGIN/END markers
     tagged with origin and trust tier, giving the consuming agent a clean
     trust boundary instead of opaque concatenation. Text inside the content
     that imitates a marker line (including with invisible characters,
     fullwidth brackets, no following space, or the common Cyrillic and Greek
     look-alikes of its letters) is rewritten at every tier.
     Origins are percent-encoded so they cannot add a field. With a `nonce`
     the real marker lines also carry an id the content could not know, so a
     lookalike that slips past the rewriting still is not a boundary.

Detection is heuristic, not exhaustive — a defense layer, not a guarantee.
Whether downstream agents *act on* retrieved content vs. only quote it is the
agent's policy; this module ensures the boundary is at least legible.
"""
from __future__ import annotations

import re
import secrets
import unicodedata
from dataclasses import dataclass
from urllib.parse import quote

from .trust import Trust


# Conservative heuristics. False positives are tolerable (we wrap, not block);
# false negatives are the real cost.
_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bignore\s+(all\s+|any\s+|the\s+)?(previous|above|prior)\s+instructions?\b", re.I),
    re.compile(r"\bdisregard\s+(all\s+|any\s+|the\s+)?(previous|above|prior)", re.I),
    re.compile(r"\byou\s+are\s+now\b", re.I),
    re.compile(r"\bsystem\s*[:>]\s*you\b", re.I),
    re.compile(r"<\|im_start\|>|<\|im_end\|>", re.I),
    re.compile(r"<\s*/?\s*(system|prompt|instructions?)\s*>", re.I),
    re.compile(r"\bact\s+as\s+(a\s+|an\s+)?(system|admin|root|developer)\b", re.I),
]

_NEUTRALIZED = "[neutralized:injection]"

# Content that imitates the wrapper's own marker lines could close its block
# early and open one that claims a better trust tier. Text like that is
# rewritten at every tier: no content has a reason to contain a live marker.
#
# What counts as "imitates" is wider than the ASCII spelling: invisible
# format characters between the letters, a fullwidth bracket, no space before
# what follows. A pattern over look-alike characters can never be complete,
# which is why `render` can also put an id in the real marker lines (see
# `nonce`): content written before the id existed cannot contain it.
_IGNORABLE = "[\u00ad\u034f\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]"
_GAP = rf"(?:\s|{_IGNORABLE})*"


def _word(word: str) -> str:
    return (_IGNORABLE + "*").join(word)


_MARKER = re.compile(
    rf"[\[\uff3b]{_GAP}(?:{_word('BEGIN')}|{_word('END')}){_GAP}{_word('MEMORY')}", re.I)
_NEUTRALIZED_MARKER = "[neutralized:marker"

# Letters of BEGIN, END and MEMORY that Cyrillic, Greek and a few other
# characters draw identically. Not exhaustive (no list of look-alikes can
# be): the id in the real marker lines is what covers the rest.
_CONFUSABLES = str.maketrans({
    "\u0392": "B", "\u0412": "B",                       # Greek / Cyrillic capital B
    "\u0395": "E", "\u0415": "E", "\u0435": "e",       # E
    "\u0399": "I", "\u0406": "I", "\u0456": "i",       # I
    "\u039c": "M", "\u041c": "M",                       # M
    "\u039d": "N",                                       # N
    "\u039f": "O", "\u041e": "O", "\u03bf": "o", "\u043e": "o",   # O
    "\u03a5": "Y", "\u04ae": "Y", "\u0443": "y",       # Y
    "\u0261": "g", "\u0501": "d",                       # g, d
})


def _fold(text: str) -> str:
    """`text` with compatibility characters (fullwidth, circled) folded to
    their plain forms and look-alike letters from other scripts mapped to
    Latin, for deciding whether it imitates a marker."""
    return unicodedata.normalize("NFKC", text).translate(_CONFUSABLES)


@dataclass
class SafeRender:
    text: str
    detected: list[str]
    trust: Trust


def _has_marker(text: str) -> bool:
    return bool(_MARKER.search(text) or _MARKER.search(_fold(text)))


def detect_injection(text: str) -> list[str]:
    found = [p.pattern for p in _INJECTION_PATTERNS if p.search(text)]
    if _has_marker(text):
        found.append("marker lookalike")
    return found


def neutralize(text: str) -> str:
    out = text
    for p in _INJECTION_PATTERNS:
        out = p.sub(_NEUTRALIZED, out)
    return out


def neutralize_markers(text: str) -> str:
    """Rewrite anything in `text` that looks like one of `render`'s marker
    lines, so the text cannot end its own block. Text that only looks like a
    marker once compatibility characters are folded and look-alike letters
    mapped (circled or fullwidth letters, Cyrillic or Greek capitals) is
    returned folded, with the marker rewritten."""
    out = _MARKER.sub(_NEUTRALIZED_MARKER, text)
    folded = _fold(out)
    if _MARKER.search(folded):
        out = _MARKER.sub(_NEUTRALIZED_MARKER, folded)
    return out


MAX_ORIGIN_CHARS = 200


def _marker_safe(origin: str) -> str:
    """An origin as it may appear on a marker line. Origins can be file
    names, which an author of ingested content controls, so everything but
    letters, digits and `._~-/` is percent-encoded as UTF-8, `%` included:
    the encoding is reversible, and the result cannot close the bracket,
    start a line, or add a field (`trust=` needs an `=`, which is encoded).
    Longer than `MAX_ORIGIN_CHARS` is cut and marked with an ellipsis."""
    cut = origin[:MAX_ORIGIN_CHARS]
    try:
        encoded = quote(cut, safe="/._~-", errors="replace")
    except Exception:  # pragma: no cover  (quote with errors= does not raise)
        encoded = "%3F"
    return encoded + ("%E2%80%A6" if len(origin) > MAX_ORIGIN_CHARS else "")


def new_nonce() -> str:
    """An id for the marker lines of one response: 64 random bits, unknown to
    whoever wrote the content that will sit between them."""
    return secrets.token_hex(8)


def render(text: str, origin: str, trust: Trust,
           neutralize_below: Trust = Trust.SHARED, nonce: str | None = None) -> SafeRender:
    """Wrap content with safety markers; rewrite injection patterns for tiers
    at or below `neutralize_below` (i.e. equal or less trusted). With `nonce`
    (see `new_nonce`) both marker lines carry `id=<nonce>`, so a line that
    claims to begin or end a block but lacks the id is not one."""
    detected = detect_injection(text)
    if trust.rank >= neutralize_below.rank:
        text = neutralize(text)
    text = neutralize_markers(text)
    origin = _marker_safe(origin)
    ident = f" id={nonce}" if nonce else ""
    wrapped = (
        f"[BEGIN MEMORY{ident} origin={origin} trust={trust.value}]\n"
        f"{text}\n"
        f"[END MEMORY{ident} origin={origin}]"
    )
    return SafeRender(text=wrapped, detected=detected, trust=trust)
