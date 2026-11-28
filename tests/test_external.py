import pytest

from cortex.adapters.external import ExternalBrain


def test_no_endpoint_is_inert():
    b = ExternalBrain()
    assert b.search("anything") == []
    assert b.status()["ok"] is False


def test_endpoint_without_allowlist_is_rejected():
    with pytest.raises(ValueError):
        ExternalBrain(endpoint="https://example.com/recall")


def test_endpoint_outside_allowlist_is_rejected():
    with pytest.raises(ValueError):
        ExternalBrain(endpoint="https://evil.com/recall",
                      endpoint_allowlist=["https://example.com/"])


def test_endpoint_inside_allowlist_is_accepted():
    b = ExternalBrain(endpoint="https://example.com/recall",
                      endpoint_allowlist=["https://example.com/"])
    assert b.endpoint == "https://example.com/recall"


def test_non_http_scheme_is_rejected():
    with pytest.raises(ValueError):
        ExternalBrain(endpoint="file:///etc/passwd",
                      endpoint_allowlist=["file:///etc/"])
