import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from cortex import Router, deny_force_modes
from cortex.adapters.locus import LocusBrain
from cortex.server import serve_background


def _post(url: str, body: dict) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8")
    req = Request(url, data=data, method="POST",
                  headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=2) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _get(url: str) -> tuple[int, object]:
    with urlopen(url, timeout=2) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_health_endpoint():
    r = Router({"locus": LocusBrain()})
    httpd, port = serve_background(r)
    try:
        code, body = _get(f"http://127.0.0.1:{port}/health")
        assert code == 200 and body == {"ok": True}
    finally:
        httpd.shutdown()
        r.close()


def test_tools_returns_recall_schema():
    r = Router({"locus": LocusBrain()})
    httpd, port = serve_background(r)
    try:
        code, body = _get(f"http://127.0.0.1:{port}/tools")
        assert code == 200
        assert any(t["name"] == "recall" for t in body)
    finally:
        httpd.shutdown()
        r.close()


def test_recall_post_returns_results():
    r = Router({"locus": LocusBrain()})
    httpd, port = serve_background(r)
    try:
        code, body = _post(f"http://127.0.0.1:{port}/recall",
                           {"query": "Alice", "limit": 3})
        assert code == 200
        assert "results" in body and "intent" in body
    finally:
        httpd.shutdown()
        r.close()


def test_recall_post_validates_required_query():
    r = Router({"locus": LocusBrain()})
    httpd, port = serve_background(r)
    try:
        code, body = _post(f"http://127.0.0.1:{port}/recall", {"limit": 3})
        assert code == 400
        assert "query" in body["error"]
    finally:
        httpd.shutdown()
        r.close()


def test_recall_post_rejects_bad_json():
    r = Router({"locus": LocusBrain()})
    httpd, port = serve_background(r)
    try:
        req = Request(f"http://127.0.0.1:{port}/recall",
                      data=b"not-json", method="POST",
                      headers={"Content-Type": "application/json",
                               "Content-Length": "8"})
        try:
            urlopen(req, timeout=2)
            assert False, "expected 400"
        except HTTPError as e:
            assert e.code == 400
    finally:
        httpd.shutdown()
        r.close()


def test_recall_post_authz_returns_403():
    r = Router({"locus": LocusBrain()}, authorizer=deny_force_modes)
    httpd, port = serve_background(r)
    try:
        code, body = _post(f"http://127.0.0.1:{port}/recall",
                           {"query": "Alice", "gate": "force_fanout"})
        assert code == 403
        assert "force_fanout" in body["error"]
    finally:
        httpd.shutdown()
        r.close()


def test_unknown_route_returns_404():
    r = Router({"locus": LocusBrain()})
    httpd, port = serve_background(r)
    try:
        try:
            urlopen(f"http://127.0.0.1:{port}/nope", timeout=2)
            assert False, "expected 404"
        except HTTPError as e:
            assert e.code == 404
    finally:
        httpd.shutdown()
        r.close()
