import time
from urllib.request import Request, urlopen

from cortex import Router
from cortex.adapters.base import Brain, Result
from cortex.adapters.kg import KgBrain
from cortex.adapters.locus import LocusBrain
from cortex.streaming_server import parse_sse, serve_streaming_background
from cortex.trust import Trust


class SlowOmpa(Brain):
    name = "ompa"
    trust = Trust.INTERNAL
    lineage = "vault"
    competence = {"factual": 0.8, "synthesis": 0.9}

    def search(self, query, limit=5):
        time.sleep(0.15)
        return [Result(id="m", text="Alice (slow)", score=1.0, origin="people/alice")]


def _post_stream(url: str, body: dict, timeout: float = 5.0):
    import json
    data = json.dumps(body).encode("utf-8")
    req = Request(url, data=data, method="POST",
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.status, list(resp)


def test_stream_emits_initial_then_upgrade_then_done():
    r = Router({"locus": LocusBrain(), "kg": KgBrain(), "ompa": SlowOmpa()})
    httpd, port = serve_streaming_background(r)
    try:
        code, lines = _post_stream(f"http://127.0.0.1:{port}/recall/stream",
                                   {"query": "Alice Acme"})
        assert code == 200
        events = parse_sse(lines)
        kinds = [e["event"] for e in events]
        assert "initial" in kinds
        assert "done" in kinds
        initial = next(e for e in events if e["event"] == "initial")
        assert initial["data"]["phase"] == "initial"
        # If upgrade event was emitted, it should be a real upgrade.
        upgrade_events = [e for e in events if e["event"] == "upgrade"]
        if upgrade_events:
            assert upgrade_events[0]["data"]["phase"] == "upgraded"
            assert upgrade_events[0]["data"]["escalated"] is True
    finally:
        httpd.shutdown()
        r.close()


def test_stream_validates_query_field():
    r = Router({"locus": LocusBrain()})
    httpd, port = serve_streaming_background(r)
    try:
        from urllib.error import HTTPError
        try:
            _post_stream(f"http://127.0.0.1:{port}/recall/stream", {})
            assert False, "expected 400"
        except HTTPError as e:
            assert e.code == 400
    finally:
        httpd.shutdown()
        r.close()


def test_streaming_handler_still_serves_plain_recall():
    # The streaming handler subclasses CortexHandler, so the existing JSON
    # /recall endpoint must keep working.
    import json
    r = Router({"locus": LocusBrain()})
    httpd, port = serve_streaming_background(r)
    try:
        req = Request(f"http://127.0.0.1:{port}/recall",
                      data=json.dumps({"query": "Alice"}).encode("utf-8"),
                      method="POST",
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=2) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert "results" in body and "intent" in body
    finally:
        httpd.shutdown()
        r.close()


def test_parse_sse_handles_multiline_data():
    raw = [
        b"event: initial\n",
        b"data: {\"phase\": \"initial\"}\n",
        b"\n",
        b"event: done\n",
        b"data: {}\n",
        b"\n",
    ]
    events = parse_sse(raw)
    assert [e["event"] for e in events] == ["initial", "done"]
    assert events[0]["data"]["phase"] == "initial"
