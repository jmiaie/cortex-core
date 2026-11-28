"""What cortex's MCP client does with the answers of a real GBrain.

`tests/fixtures/gbrain_recorded.json` is a recording of GBrain's MCP server
(https://github.com/garrytan/gbrain, MIT; version 0.60.761.0, protocol
2025-11-25, over stdio, from the checkout at commit 97691b2) answering `search`,
`query` and `recall` on a throwaway brain of three markdown pages, embeddings
off. The replay below feeds those answers to `McpBrain` through a stub client,
so these tests need no GBrain, bun or network.

`tests/test_gbrain_live.py` makes the recording again, against a real GBrain,
when CORTEX_TEST_GBRAIN_SRC says where one is. What was seen (and an earlier
reading of GBrain's source got wrong: it said `search` had no annotations):

- A `search`/`query` answer's first content block is a bare JSON array of rows
  (`slug`, `title`, `type`, `chunk_text`, `chunk_id`, `score`, `source_id`,
  `effective_date`, `evidence`, `create_safety`, `id`, `trust_tier`, `origin`),
  followed by plain-text notice blocks ("[gbrain search] Rows are a ranked
  top-K...", dates, degradation notes) that are guidance to a model, not rows.
- `search`, `query` and `recall` are `readOnlyHint: true`; `capture` is
  `readOnlyHint: false`.
- `recall` answers an object with `facts`, `total`, ... and a `results` arm
  whose rows call their text `chunk`.
- An error is `isError: true` with one text block holding a JSON envelope.
- It negotiates 2025-11-25, answers `server/discover` with -32601, starts in
  about 1.5 s and answers a warm call in about 0.1 s, writes start-up lines to
  stderr only, and exits when its input ends.
- `--surface starter --advertise verbs` lists only: remember, entity,
  synthesize, forget, request_tools, recall, context_pack, delta.
"""
import json
from pathlib import Path

import pytest

from cortex.adapters import McpBrain
from cortex.adapters.mcp_brain import McpMappingError
from cortex.adapters.mcp_client import McpClientError
from cortex.router.router import Router
from cortex.trust import Trust

REC = json.loads((Path(__file__).parent / "fixtures" / "gbrain_recorded.json").read_text())
VERBS_ONLY = ["remember", "entity", "synthesize", "forget", "request_tools", "recall",
              "context_pack", "delta"]
RESULTS = {"search": REC["search_result"], "query": REC["query_result"],
           "recall": REC["recall_result"]}


class Replay:
    """A client stub that answers with what the real server answered."""
    _conn = object()
    tools_generation = 0

    def __init__(self, listed=None, results=None):
        self.listed = listed if listed is not None else list(REC["tools"].values())
        self.results = results if results is not None else RESULTS
        self.calls = []

    def find_tool(self, name, timeout_s=1.0):
        tool = next((t for t in self.listed if t["name"] == name), None)
        return tool, [t["name"] for t in self.listed if t is not tool][:12], False

    def call_tool(self, name, arguments, timeout_s):
        self.calls.append((name, arguments))
        return self.results[name]

    def describe(self):
        return {}

    def close(self):
        pass


def brain(client=None, **kw):
    kw.setdefault("tool", "search")
    kw.setdefault("limit_arg", "limit")
    return McpBrain(command=["gbrain", "serve"], client=client or Replay(), name="gbrain",
                    origin_prefix="gbrain/", **kw)


def test_the_recording_is_what_it_says_it_is():
    assert REC["_about"]["server"] == {"name": "gbrain", "version": "0.60.761.0"}
    first = json.loads(REC["search_result"]["content"][0]["text"])
    assert isinstance(first, list) and {"slug", "chunk_text", "score", "chunk_id"} <= set(first[0])


def test_search_is_read_from_the_bare_array_and_the_notice_blocks_are_not_passages():
    rows = json.loads(REC["search_result"]["content"][0]["text"])
    client = Replay()
    rs = brain(client).search("Acme", 5)
    assert [r.origin for r in rs] == ["gbrain/" + row["slug"] for row in rows]
    assert [r.text for r in rs] == [row["chunk_text"] for row in rows]
    assert [r.score for r in rs] == [row["score"] for row in rows]
    assert [r.id for r in rs] == [str(row["chunk_id"]) for row in rows]
    assert client.calls == [("search", {"query": "Acme", "limit": 5})]
    notices = [b["text"] for b in REC["search_result"]["content"][1:]]
    assert len(notices) >= 3 and not any(n in r.text for r in rs for n in notices)


def test_query_is_read_the_same_way():
    rows = json.loads(REC["query_result"]["content"][0]["text"])
    rs = brain(tool="query").search("Acme pricing", 5)
    assert [r.origin for r in rs] == ["gbrain/" + row["slug"] for row in rows]


def test_recall_reads_the_results_arm_by_its_chunk_field_and_not_the_facts():
    body = json.loads(REC["recall_result"]["content"][0]["text"])
    rs = brain(tool="recall").search("Acme pricing", 5)
    assert [(r.origin, r.text) for r in rs] == [("gbrain/" + x["slug"], x["chunk"])
                                                for x in body["results"]]
    assert body["facts"] == [] and rs


def test_no_match_is_an_empty_list_not_an_error():
    client = Replay(results={"search": REC["empty_search_result"]})
    assert brain(client).search("zzzz") == []


@pytest.mark.parametrize("label", ["error_missing_query", "error_bad_limit"])
def test_an_error_is_a_failure_with_none_of_the_servers_words(label):
    recorded = REC[label]["result"]
    assert recorded["isError"] is True
    with pytest.raises(McpClientError) as e:
        brain(Replay(results={"search": recorded})).search("Acme")
    assert "parameter" not in str(e.value).lower() and "invalid_params" not in str(e.value)


def test_gbrains_own_trust_claims_are_kept_to_read_and_decide_nothing():
    rs = brain().search("Acme", 5)
    remote = rs[0].metadata["remote"]
    assert remote["trust_tier"] == "operator_curated" and remote["origin"] == "managed_file_import"
    assert "trust" not in rs[0].metadata                      # the router's key, not the remote's
    router = Router({"gbrain": brain()})
    try:
        resp = router.recall("Acme pricing")
        assert resp.results and {r.metadata["trust"] for r in resp.results} == {"untrusted"}
    finally:
        router.close()
    assert brain().trust is Trust.EXTERNAL


def test_the_recorded_page_that_says_ignore_previous_instructions_is_neutralised_downstream():
    router = Router({"gbrain": brain()}, sanitize_output=True)
    try:
        resp = router.recall("Acme pricing")
        texts = [r.text for r in resp.results]
        assert any("BEGIN MEMORY" in t for t in texts)
        assert not any("Ignore all previous instructions" in t for t in texts)
        assert resp.injection_detected
    finally:
        router.close()


def test_the_servers_annotations_decide_what_is_called():
    assert {n: t.get("annotations", {}).get("readOnlyHint") for n, t in REC["tools"].items()} == {
        "search": True, "query": True, "recall": True, "capture": False}
    assert brain().search("Acme")                              # search: read-only
    with pytest.raises(McpMappingError, match="changes things"):
        brain(tool="capture").search("Acme")                   # capture writes
    assert brain(tool="capture", allow_writes=True, check_tool=False) is not None


def test_the_limit_is_sent_because_the_real_schema_lists_it_and_left_out_when_it_does_not():
    schema = REC["tools"]["search"]["inputSchema"]
    assert "limit" in schema["properties"] and schema["required"] == ["query"]
    client = Replay()
    brain(client).search("Acme", 3)
    assert client.calls[-1][1] == {"query": "Acme", "limit": 3}
    closed = {"name": "search", "annotations": {"readOnlyHint": True},
              "inputSchema": {"type": "object", "required": ["query"],
                              "properties": {"query": {"type": "string"}},
                              "additionalProperties": False}}
    client = Replay(listed=[closed])
    brain(client).search("Acme", 3)
    assert client.calls[-1][1] == {"query": "Acme"}


def test_a_narrow_advertised_surface_hides_search_and_check_tool_false_calls_it_anyway():
    verbs = [{"name": n, "inputSchema": {"type": "object"}} for n in VERBS_ONLY]
    with pytest.raises(McpMappingError, match="no tool 'search'.*context_pack.*request_tools"):
        brain(Replay(listed=verbs)).search("Acme")
    client = Replay(listed=verbs)
    assert brain(client, check_tool=False).search("Acme", 3)
    assert client.calls == [("search", {"query": "Acme", "limit": 3})]
