"""A real-text corpus that needs nothing installed: the docstrings of the
Python standard library, one document per module.

The synthetic corpus is 58 one-line templated files whose queries share exact
tokens with their answers; it produces a handful of score patterns and cannot
tell a good gate signal from a bad one. This corpus is a few hundred thousand
characters of real prose with a known right answer per query (the module a
query was drawn from), plus off-topic queries that have no right answer.

Sources are read and parsed, never imported, so building it has no side
effects. The text depends on the Python version, so numbers measured on it
are comparable only within one version.
"""
from __future__ import annotations

import ast
import random
import re
import sys
import sysconfig
from pathlib import Path

from .synthetic import BenchQuery, CorpusItem

_SKIP = {"antigravity", "this", "idlelib", "tkinter", "turtle", "turtledemo",
         "lib2to3", "ensurepip", "pydoc_data", "test", "distutils"}
_MAX_CHARS = 15000

_STOP = set(
    "the a an of and or to for in on with this that is are be as by it its from at "
    "module python provides provide interface functions function support various "
    "using used use which can into".split())

# No right answer exists in the corpus for these.
OFF_TOPIC = [
    "sourdough starter hydration ratio", "mortgage refinancing interest rates",
    "how to prune tomato plants", "best hiking trails near zurich",
    "flight delay compensation rules europe", "quarterly revenue forecast acme",
    "dentist appointment address", "table reservation for dinner on friday",
    "train time schedule to paris", "who works at globex",
    "tell me about the merger with initech", "salary bands for senior designers",
    "wedding guest list seating", "marathon training plan week 12",
    "recipe for lamb tagine", "kubernetes ingress annotations nginx",
    "postgres vacuum autovacuum thresholds", "react hooks dependency array",
    "terraform state lock dynamodb", "rust borrow checker lifetime elision",
    "quarterly okr review notes", "customer churn cohort analysis",
    "visa requirements for japan", "guitar chord progression in d minor",
    "tax deduction home office", "puppy vaccination schedule",
    "board meeting minutes september", "electric car charging stations map",
    "alice phone number", "bob birthday gift ideas",
]


def _sources() -> list[tuple[str, Path]]:
    root = Path(sysconfig.get_path("stdlib"))
    found: dict[str, Path] = {}
    for p in root.glob("*.py"):
        found[p.stem] = p
    for p in root.iterdir():
        if p.is_dir() and (p / "__init__.py").exists():
            found[p.name] = p / "__init__.py"
    known = getattr(sys, "stdlib_module_names", None)
    return sorted((name, path) for name, path in found.items()
                  if not name.startswith("_") and name not in _SKIP
                  and (known is None or name in known))


def _document(name: str, path: Path) -> tuple[str, str] | None:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return None
    doc = (ast.get_docstring(tree) or "").strip()
    synopsis = doc.split("\n")[0].strip()
    if len(synopsis.split()) < 3:
        return None
    parts = [f"{name}\n\n{doc}"]
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    for node in tree.body:
        if not isinstance(node, defs) or node.name.startswith("_"):
            continue
        text = ast.get_docstring(node)
        if text:
            parts.append(f"{node.name}\n{text}")
        if isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, defs[:2]) and not sub.name.startswith("_"):
                    text = ast.get_docstring(sub)
                    if text:
                        parts.append(f"{node.name}.{sub.name}\n{text}")
    return synopsis, "\n\n".join(parts)[:_MAX_CHARS]


def make_corpus(max_modules: int | None = None) -> list[CorpusItem]:
    """One item per standard-library module that has a docstring, in name
    order. Origins are `docs/<module>`, which the default trust policy treats
    as first-party."""
    items: list[CorpusItem] = []
    for name, path in _sources():
        doc = _document(name, path)
        if doc is None:
            continue
        synopsis, text = doc
        items.append(CorpusItem(origin=f"docs/{name}", text=text,
                                metadata={"module": name, "synopsis": synopsis}))
        if max_modules is not None and len(items) >= max_modules:
            break
    return items


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[A-Za-z][A-Za-z0-9_]+", text.lower())
            if w not in _STOP and len(w) > 2]


def make_natural_queries(corpus: list[CorpusItem], seed: int = 0) -> list[BenchQuery]:
    """Queries that do not reuse the documents' wording, the way a person or an
    agent asks: a question around the module's name, a how-to around two words
    of its synopsis, and those two words with two words drawn from the corpus's
    docstrings added, so the right document usually lacks half of what was asked
    for. (The extra words are drawn from every document, the right one included,
    so about one noisy query in twelve asks for words the right document does
    contain; changing that would change every number measured on this set.)
    Labelled `question`, `howto` and `noisy`; plus the same off-topic queries.

    They are the hard case for anything that counts shared words (the gate's
    match strength): the right answer contains only part of the query."""
    rng = random.Random(seed)
    distractors = sorted({w for item in corpus for w in _words(item.text[200:3000])
                          if len(w) > 4})
    queries: list[BenchQuery] = []
    for item in corpus:
        name, synopsis = item.metadata["module"], item.metadata["synopsis"]
        expected = {item.origin}
        head = [w for w in _words(synopsis) if w != name]
        queries.append(BenchQuery(query=f"what does the {name} module do",
                                  expected_origins=expected, intent="question"))
        if len(head) >= 2:
            pair = rng.sample(head, 2)
            queries.append(BenchQuery(query=f"how do I use {pair[0]} and {pair[1]} in python",
                                      expected_origins=expected, intent="howto"))
            queries.append(BenchQuery(query=" ".join(pair + rng.sample(distractors, 2)),
                                      expected_origins=expected, intent="noisy"))
    queries += [BenchQuery(query=q, expected_origins=set(), intent="off_topic")
                for q in OFF_TOPIC]
    return queries


def make_queries(corpus: list[CorpusItem], seed: int = 0) -> list[BenchQuery]:
    """Up to four queries per module, each expecting that module's document,
    labelled by how they were drawn (`BenchQuery.intent` carries the label):

      name       the module's name
      synopsis   the first line of its docstring
      words2     two words from that line
      body3      three words from the body

    plus `off_topic` queries, which expect nothing.
    """
    rng = random.Random(seed)
    queries: list[BenchQuery] = []
    for item in corpus:
        name, synopsis = item.metadata["module"], item.metadata["synopsis"]
        expected = {item.origin}
        queries.append(BenchQuery(query=name, expected_origins=expected, intent="name"))
        queries.append(BenchQuery(query=synopsis, expected_origins=expected, intent="synopsis"))
        head = [w for w in _words(synopsis) if w != name]
        if len(head) >= 2:
            queries.append(BenchQuery(query=" ".join(rng.sample(head, 2)),
                                      expected_origins=expected, intent="words2"))
        body = sorted({w for w in _words(item.text[200:6000]) if len(w) > 4})
        if len(body) >= 3:
            queries.append(BenchQuery(query=" ".join(rng.sample(body, 3)),
                                      expected_origins=expected, intent="body3"))
    queries += [BenchQuery(query=q, expected_origins=set(), intent="off_topic")
                for q in OFF_TOPIC]
    return queries
