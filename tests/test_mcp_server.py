"""MCP server contract: in-memory client, pinned tool schema, auth 401, rate limit 429."""

import asyncio
import hashlib
import json
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest
import uvicorn
from fastmcp import Client
from fastmcp.exceptions import ToolError

from retrieveval.corpus import corpus_paths, load_chunks
from retrieveval.mcp.server import create_server, parse_keys
from retrieveval.systems import build_retriever

TOOL_SCHEMA_SHA = "99179845fc8343a1cfd1ed4735ae09571a7be107630beb70affd9b780a21c1f1"

_CACHED: dict[str, object] = {}


def _get(**kw):
    """Shared server instances (building one loads the chunks + retriever)."""
    key = repr(sorted(kw.items()))
    if key not in _CACHED:
        _CACHED[key] = create_server(keys={}, **kw)
    return _CACHED[key]


def _fast_retriever():
    if "bm25" not in _CACHED:
        _CACHED["bm25"] = build_retriever("bm25", load_chunks(corpus_paths("docs")["chunks"]))
    return _CACHED["bm25"]


def _run(coro):
    return asyncio.run(coro)


def test_parse_keys():
    assert parse_keys("tok1,tok2=alice") == {"tok1": "client-0", "tok2": "alice"}


def test_tool_schema_pinned():
    mcp = _get()

    async def go():
        async with Client(mcp) as client:
            return await client.list_tools()

    tools = _run(go())
    assert sorted(t.name for t in tools) == ["get_chunk", "search_docs"]
    payload = sorted((t.name, json.dumps(t.input_schema, sort_keys=True)) for t in tools)
    digest = hashlib.sha256(json.dumps(payload).encode("utf-8")).hexdigest()
    assert digest == TOOL_SCHEMA_SHA


def test_search_docs_and_get_chunk_shape():
    mcp = _get()

    async def go():
        async with Client(mcp) as client:
            res = await client.call_tool("search_docs", {"query": "pod disruption budget", "k": 3})
            hits = res.data
            chunk = await client.call_tool("get_chunk", {"chunk_id": hits[0]["id"]})
            return hits, chunk.data

    hits, chunk = _run(go())
    assert 1 <= len(hits) <= 3
    for hit in hits:
        assert {"id", "title", "text"} <= set(hit)
        assert hit["text"].strip()
    assert chunk["id"] == hits[0]["id"]
    assert chunk["text"] == hits[0]["text"]


def test_unknown_chunk_is_a_tool_error():
    mcp = _get()

    async def go():
        async with Client(mcp) as client:
            await client.call_tool("get_chunk", {"chunk_id": "nope/none#99"})

    with pytest.raises(ToolError) as err:
        _run(go())
    assert "unknown chunk id" in str(err.value)


def test_rate_limit_raises_429():
    mcp = _get(rate_capacity=2, rate_refill=0.001)

    async def go():
        async with Client(mcp) as client:
            await client.call_tool("search_docs", {"query": "pod", "k": 1})
            await client.call_tool("search_docs", {"query": "pod", "k": 1})
            await client.call_tool("search_docs", {"query": "pod", "k": 1})

    with pytest.raises(ToolError) as err:
        _run(go())
    assert "429" in str(err.value)


def test_span_log_records_genai_attributes(tmp_path):
    log = tmp_path / "spans.jsonl"
    mcp = create_server(keys={}, log_path=str(log), retriever=_fast_retriever())

    async def go():
        async with Client(mcp) as client:
            await client.call_tool("search_docs", {"query": "probe", "k": 1})

    _run(go())
    lines = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(lines) == 1
    attrs = lines[0]["attributes"]
    assert attrs["gen_ai.operation.name"] == "execute_tool"
    assert attrs["gen_ai.tool.name"] == "search_docs"
    assert attrs["gen_ai.cost.usd"] == 0.0
    assert lines[0]["status"]["code"] == "OK"


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def test_http_requires_bearer():
    mcp = create_server(keys={"good-token": "t1"}, retriever=_fast_retriever())
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(mcp.http_app(), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(200):
            if server.started:
                break
            time.sleep(0.05)
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp",
            data=json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
            ).encode(),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
        )
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req, timeout=5)
        assert err.value.code == 401
    finally:
        server.should_exit = True
        thread.join(timeout=5)
