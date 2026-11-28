"""Locus engine adapter tests.

Locus is an optional dep — most environments won't have it installed.
We exercise the import-time failure mode unconditionally and the happy
path only when the dep is present (skipped otherwise).
"""
import importlib

import pytest

from cortex.adapters import locus_engine
from cortex.adapters.locus_engine import LocusEngineBrain


def _locus_available() -> bool:
    try:
        importlib.import_module("locus")
        return True
    except ImportError:
        return False


def test_constructor_raises_clear_error_when_locus_missing(monkeypatch):
    # Force the require path to raise even if locus happens to be installed.
    def _boom():
        raise ImportError("simulated absence")
    monkeypatch.setattr(locus_engine, "_require_locus", _boom)
    with pytest.raises(ImportError):
        LocusEngineBrain()


@pytest.mark.skipif(not _locus_available(), reason="locus package not installed")
def test_search_maps_scored_chunks_to_results(tmp_path):  # pragma: no cover - opt-in
    b = LocusEngineBrain(store_path=str(tmp_path / "store"))
    # We don't seed an index; just verify the surface returns a list[Result]
    # without raising, even on an empty corpus.
    out = b.search("nothing")
    assert isinstance(out, list)
