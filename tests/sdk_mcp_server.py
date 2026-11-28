"""A memory-style MCP server built with the official Python SDK, run over stdio
by the conformance tests as a second counterparty for cortex's MCP client."""
import sys

from mcp.server.mcpserver import MCPServer

server = MCPServer("sdk-memory")

PAGES = [
    {"slug": "people/alice", "chunk_text": "Alice runs engineering at Acme.", "score": 0.91},
    {"slug": "notes/acme", "chunk_text": "Acme signed the pilot.", "score": 0.40},
]


@server.tool(annotations={"readOnlyHint": True})
def search(query: str, limit: int = 5) -> dict:
    """Search the pages."""
    return {"results": [p for p in PAGES if "acme" in (p["chunk_text"] + query).lower()][:limit],
            "query": query}


@server.tool(annotations={"readOnlyHint": False, "destructiveHint": False})
def log_query(query: str) -> dict:
    """Records the query (changes things)."""
    return {"results": [{"slug": "log", "text": query}]}


@server.tool()
def remember(text: str) -> str:
    """Store a note (changes things)."""
    return "stored"


if __name__ == "__main__":
    transport = sys.argv[1] if len(sys.argv) > 1 else "stdio"
    if transport == "stdio":
        server.run("stdio")
    else:                                   # sdk_mcp_server.py streamable-http PORT
        server.run(transport, host="127.0.0.1", port=int(sys.argv[2]))
