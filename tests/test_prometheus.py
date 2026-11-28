from urllib.request import urlopen

from cortex import PrometheusTelemetry, Router
from cortex.adapters.locus import LocusBrain
from cortex.server import serve_background


def test_records_counters_and_histogram():
    p = PrometheusTelemetry()
    p.record({
        "intent": "factual", "escalated": True, "latency_ms": 7.5,
        "principal": "alice", "conflict_count": 1, "injection_count": 0,
        "brain_outcomes": [
            {"brain": "locus", "status": "ok", "rejected": 0, "latency_ms": 1},
            {"brain": "kg", "status": "timeout", "rejected": 0, "latency_ms": 0},
        ],
    })
    p.record({
        "intent": "factual", "escalated": False, "latency_ms": 120,
        "principal": "alice",
        "brain_outcomes": [{"brain": "locus", "status": "ok",
                            "rejected": 2, "latency_ms": 1}],
    })
    text = p.render()
    # Counter exposure
    assert 'cortex_recall_total{intent="factual",principal="alice"} 2' in text
    assert 'cortex_recall_escalated_total{intent="factual"} 1' in text
    assert 'cortex_brain_call_total{brain="locus",status="ok"} 2' in text
    assert 'cortex_brain_call_total{brain="kg",status="timeout"} 1' in text
    assert 'cortex_brain_rejected_total{brain="locus"} 2' in text
    assert 'cortex_conflicts_total 1' in text
    # Histogram exposure (Prometheus 0.0.4 shape)
    assert "# TYPE cortex_recall_latency_ms histogram" in text
    assert "cortex_recall_latency_ms_count 2" in text
    assert "cortex_recall_latency_ms_sum" in text
    # 7.5ms falls into le="10" (so bucket >=10 contains 1)
    assert 'cortex_recall_latency_ms_bucket{le="10"} 1' in text
    # both observations fit under +Inf
    assert 'cortex_recall_latency_ms_bucket{le="+Inf"} 2' in text


def test_metrics_endpoint_is_disabled_when_not_configured():
    r = Router({"locus": LocusBrain()})
    httpd, port = serve_background(r)
    try:
        from urllib.error import HTTPError
        try:
            urlopen(f"http://127.0.0.1:{port}/metrics", timeout=2)
            assert False, "expected 404"
        except HTTPError as e:
            assert e.code == 404
    finally:
        httpd.shutdown()
        r.close()


def test_metrics_endpoint_returns_prom_text_when_configured():
    p = PrometheusTelemetry()
    r = Router({"locus": LocusBrain()}, telemetry=p)
    httpd, port = serve_background(r, metrics=p)
    try:
        r.recall("Alice")
        with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=2) as resp:
            assert resp.status == 200
            assert resp.headers["Content-Type"].startswith("text/plain")
            body = resp.read().decode("utf-8")
        assert "cortex_recall_total" in body
        assert "cortex_recall_latency_ms_count" in body
    finally:
        httpd.shutdown()
        r.close()


def test_label_escaping():
    p = PrometheusTelemetry()
    p.record({"intent": 'evil"name', "latency_ms": 1,
              "brain_outcomes": []})
    text = p.render()
    assert 'evil\\"name' in text
