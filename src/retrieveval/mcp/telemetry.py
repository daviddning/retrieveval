"""OTel GenAI-semantic-convention-shaped span log for MCP tool calls.

One JSON line per tool call, attributes under `gen_ai.*` following the OTel
GenAI semantic conventions for tool execution, plus the custom
`gen_ai.cost.usd` attribute the convention still lacks ($0.00 for this
server: retrieval is local, no model call happens inside a tool).
"""

from __future__ import annotations

import json
import time

OP = "execute_tool"


def span_record(
    tool: str, args: dict, ok: bool, duration_ms: float, *, cost_usd: float = 0.0
) -> dict:
    """One span record in the GenAI semconv shape."""
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "name": f"{OP} {tool}",
        "duration_ms": round(duration_ms, 2),
        "status": {"code": "OK" if ok else "ERROR"},
        "attributes": {
            "gen_ai.operation.name": OP,
            "gen_ai.tool.name": tool,
            "gen_ai.tool.call.arguments.bytes": len(json.dumps(args)),
            "gen_ai.cost.usd": cost_usd,
        },
    }


class SpanLog:
    """Append-only JSONL span log; a None path disables logging."""

    def __init__(self, path: str | None = None):
        self.path = path

    def emit(self, record: dict) -> None:
        if not self.path:
            return
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
