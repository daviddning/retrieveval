"""RetriEval MCP server: the Phase C retrieve tool exposed over MCP.

Tools (deliberately no answer() tool — a model call per external tool call
would spend the API budget of whoever runs the server):
  - search_docs(query, k<=5)  hybrid retrieval (BM25 + dense, RRF over the
                              pinned docs corpus)
  - get_chunk(chunk_id)       fetch one chunk by id

Auth: static bearer keys via StaticKeyVerifier (RETRIEVEVAL_MCP_KEYS,
comma-separated tokens optionally "token=client"); per-key token bucket;
full OAuth 2.1 is out of scope. Spans: telemetry.SpanLog.

When the dense index is absent (fresh clone before `retrieval dense --build`,
CI) the server falls back to BM25 so the tool still works.

Run (streamable HTTP):  uv run python -m retrieveval.mcp.server --port 8765
"""

from __future__ import annotations

import argparse
import os
import time

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_access_token

from ..corpus import corpus_paths, load_chunks
from ..systems import build_retriever
from .auth import RateLimiter, StaticKeyVerifier
from .telemetry import SpanLog, span_record

SERVER_NAME = "retrieveval"


def parse_keys(raw: str) -> dict[str, str]:
    """Comma-separated RETRIEVEVAL_MCP_KEYS entries: token or token=client."""
    out: dict[str, str] = {}
    for i, item in enumerate(filter(None, (x.strip() for x in raw.split(",")))):
        token, _, client = item.partition("=")
        out[token.strip()] = client.strip() or f"client-{i}"
    return out


def create_server(
    *,
    keys: dict[str, str],
    rate_capacity: int = 30,
    rate_refill: float = 1.0,
    log_path: str | None = None,
    corpus: str = "docs",
    retriever=None,
) -> FastMCP:
    """Build the MCP server with auth, rate limiting and span logging."""
    paths = corpus_paths(corpus)
    chunks = load_chunks(paths["chunks"])
    by_id = {c["id"]: c for c in chunks}
    if retriever is None:
        dense = paths["dense_index"]
        retriever = (
            build_retriever("hybrid", chunks, dense_index=dense)
            if dense.is_file()
            else build_retriever("bm25", chunks)
        )
    limiter = RateLimiter(capacity=rate_capacity, refill_per_sec=rate_refill)
    spans = SpanLog(log_path)
    mcp = FastMCP(SERVER_NAME, auth=StaticKeyVerifier(keys) if keys else None)

    def _caller_key() -> str:
        token = get_access_token()
        return token.token if token else "local"

    def _guarded(tool: str, args: dict, fn):
        limiter.check(_caller_key())
        started = time.perf_counter()
        try:
            result = fn()
        except Exception:
            spans.emit(span_record(tool, args, False, (time.perf_counter() - started) * 1000))
            raise
        spans.emit(span_record(tool, args, True, (time.perf_counter() - started) * 1000))
        return result

    @mcp.tool
    def search_docs(query: str, k: int = 5) -> list[dict]:
        """Search the pinned Kubernetes docs corpus; returns up to 5 passages."""
        if not query.strip():
            raise ToolError("query must be non-empty")
        k = max(1, min(5, int(k)))

        def run() -> list[dict]:
            out: list[dict] = []
            for hit in retriever.search(query, k):
                chunk = by_id.get(hit.chunk_id)
                if chunk:
                    out.append(
                        {"id": chunk["id"], "title": chunk.get("title", ""), "text": chunk["text"]}
                    )
            return out

        return _guarded("search_docs", {"query": query, "k": k}, run)

    @mcp.tool
    def get_chunk(chunk_id: str) -> dict:
        """Fetch one chunk by id (as returned by search_docs)."""

        def run() -> dict:
            chunk = by_id.get(chunk_id)
            if chunk is None:
                raise ToolError(f"unknown chunk id: {chunk_id}")
            return {"id": chunk["id"], "title": chunk.get("title", ""), "text": chunk["text"]}

        return _guarded("get_chunk", {"chunk_id": chunk_id}, run)

    return mcp


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--log", default=os.environ.get("RETRIEVEVAL_MCP_LOG", ""))
    args = parser.parse_args()
    mcp = create_server(
        keys=parse_keys(os.environ.get("RETRIEVEVAL_MCP_KEYS", "")), log_path=args.log or None
    )
    mcp.run(
        transport="http",
        show_banner=False,
        transport_kwargs={"host": args.host, "port": args.port},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
