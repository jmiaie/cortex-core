"""OMPA engine adapter tests.

OMPA is an optional dep — most environments won't have it installed.
We exercise the import-time failure mode unconditionally and the happy
path only when the dep is present (skipped otherwise).
"""
import importlib

import pytest

from cortex.adapters import ompa_engine
from cortex.adapters.ompa_engine import OmpaEngineBrain


def _ompa_available() -> bool:
    try:
        importlib.import_module("ompa")
        return True
    except ImportError:
        return False


def test_constructor_raises_clear_error_when_ompa_missing(monkeypatch, tmp_path):
    def _boom():
        raise ImportError("simulated absence")
    monkeypatch.setattr(ompa_engine, "_require_ompa", _boom)
    with pytest.raises(ImportError):
        OmpaEngineBrain(vault_path=str(tmp_path))


@pytest.mark.skipif(not _ompa_available(), reason="ompa package not installed")
def test_search_returns_list_of_results(tmp_path):  # pragma: no cover - opt-in
    b = OmpaEngineBrain(vault_path=str(tmp_path))
    out = b.search("nothing")
    assert isinstance(out, list)
