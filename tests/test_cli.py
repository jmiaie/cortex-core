import json
from pathlib import Path

import pytest

from cortex.__main__ import main


@pytest.fixture(autouse=True)
def _no_ambient_tokens_file(monkeypatch):
    """These tests must not depend on the developer's environment."""
    monkeypatch.delenv("CORTEX_TOKENS_FILE", raising=False)


def test_recall_command_prints_json(capsys):
    rc = main(["recall", "Alice", "--limit", "3"])
    assert rc == 0
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert "intent" in parsed and "results" in parsed and "confidence" in parsed


def test_bench_command_runs_default_sweep(capsys):
    rc = main(["bench", "--people", "8", "--companies", "3"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "corpus:" in out and "gate_auto" in out


def test_analyze_command_summarizes_jsonl(tmp_path: Path, capsys):
    p = tmp_path / "events.jsonl"
    p.write_text(json.dumps({
        "intent": "factual", "escalated": False, "confidence": 0.7,
        "raw_confidence": 0.8, "latency_ms": 1.2,
        "brain_outcomes": [{"brain": "locus", "status": "ok", "rejected": 0,
                            "latency_ms": 0.5}],
    }) + "\n")
    rc = main(["analyze", str(p)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "by intent" in out and "locus" in out


def test_unknown_command_errors():
    with pytest.raises(SystemExit):
        main(["definitely-not-a-command"])


def test_serve_refuses_to_start_with_a_bad_tokens_file(tmp_path: Path, capsys, monkeypatch):
    # If validation ever regresses, fail here instead of starting a real
    # server and blocking the suite.
    monkeypatch.setattr("cortex.server.serve", lambda *a, **k: pytest.fail("server started"))
    missing = tmp_path / "nope.json"
    assert main(["serve", "--tokens-file", str(missing)]) == 2
    weak = tmp_path / "weak.json"
    weak.write_text(json.dumps({"acme": "short"}))
    assert main(["serve", "--tokens-file", str(weak)]) == 2
    err = capsys.readouterr().err
    assert "cannot load tokens" in err and "shorter than" in err


def _tokens_file(tmp_path: Path) -> Path:
    from cortex.auth import new_token, token_digest
    tokens = tmp_path / "tokens.json"
    tokens.write_text(json.dumps({"tokens": {"acme": token_digest(new_token())}}))
    return tokens


def test_serve_starts_with_auth_from_a_tokens_file(tmp_path: Path, capsys, monkeypatch):
    started = {}
    monkeypatch.setattr("cortex.server.serve",
                        lambda router, host, port, auth=None, **kw: started.update(auth=auth))
    assert main(["serve", "--port", "0", "--tokens-file", str(_tokens_file(tmp_path))]) == 0
    assert started["auth"].principals() == ["acme"]
    err = capsys.readouterr().err
    assert "bearer-token auth, 1 principal" in err and "demo brains" in err


def test_serve_reads_the_tokens_file_from_the_environment(tmp_path: Path, capsys, monkeypatch):
    started = {}
    monkeypatch.setattr("cortex.server.serve",
                        lambda router, host, port, auth=None, **kw: started.update(auth=auth))
    monkeypatch.setenv("CORTEX_TOKENS_FILE", str(_tokens_file(tmp_path)))
    assert main(["serve", "--port", "0"]) == 0
    assert started["auth"] is not None


@pytest.mark.parametrize("how", ["flag", "env"])
def test_an_empty_tokens_path_does_not_start_without_auth(how, capsys, monkeypatch):
    # A broken configuration must not quietly become "no auth".
    monkeypatch.setattr("cortex.server.serve", lambda *a, **k: pytest.fail("server started"))
    if how == "env":
        monkeypatch.setenv("CORTEX_TOKENS_FILE", "")
        argv = ["serve", "--port", "0"]
    else:
        argv = ["serve", "--port", "0", "--tokens-file", ""]
    assert main(argv) == 2
    assert "refusing to start without auth" in capsys.readouterr().err


def test_serve_without_auth_stays_on_localhost_unless_told_otherwise(capsys, monkeypatch):
    started = []
    monkeypatch.setattr("cortex.server.serve",
                        lambda router, host, port, auth=None, **kw: started.append((host, auth)))
    monkeypatch.delenv("CORTEX_TOKENS_FILE", raising=False)
    assert main(["serve", "--port", "0", "--host", "0.0.0.0"]) == 2
    assert started == [] and "refusing to listen on 0.0.0.0" in capsys.readouterr().err
    assert main(["serve", "--port", "0", "--host", "0.0.0.0", "--no-auth"]) == 0
    assert main(["serve", "--port", "0"]) == 0
    assert started == [("0.0.0.0", None), ("127.0.0.1", None)]
    assert "NO AUTH" in capsys.readouterr().err
