"""Measurement harness: synthetic corpora, accuracy/latency metrics, ablations.

The gate, consensus weighting, and calibration roadmap items can only be tuned
against numbers. This module is that numbers source. Real (non-synthetic)
corpora plug in by replacing `synthetic.make_corpus` with anything that emits
`CorpusItem`s.
"""
from .runner import BenchResult, run
from .synthetic import BenchQuery, CorpusBrain, CorpusItem, make_corpus, make_queries

__all__ = [
    "CorpusItem", "BenchQuery", "CorpusBrain",
    "make_corpus", "make_queries",
    "BenchResult", "run",
]
