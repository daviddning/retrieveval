"""Launch the Phase D agent-side ablation (docs/mcp_ablation_protocol_v1.md).

The same generic agent, with vs without the RetriEval MCP search tool, on a
seed-88 sample of 60 frozen docs questions; plus a 10-question smoke through
the streamable-HTTP MCP transport with bearer auth.

Idempotent per stage; relaunching never re-spends API calls.

Run: uv run python scripts/launch_agent_ablation.py
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import socket
import threading
import time

import uvicorn
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

from retrieveval.agentic.loop import hallucinated_citations, merge_usages
from retrieveval.agentic.metrics import summarize_arm
from retrieveval.analysis import paired_arms
from retrieveval.corpus import corpus_paths, load_chunks
from retrieveval.generation import judge as judge_mod
from retrieveval.generation.answerer import NOT_IN_CORPUS, parse_citations
from retrieveval.llm import chat, chat_turn
from retrieveval.mcp.server import create_server
from retrieveval.paths import REPO_ROOT, RUNS_DIR
from retrieveval.stats import ALPHA, SEED

EVAL = REPO_ROOT / "eval" / "questions.jsonl"
RESULTS = REPO_ROOT / "results"
EXPORT = RESULTS / "per_question_ablation_v1.jsonl"
RESULTS_FILE = RESULTS / "agent_ablation_v1.json"
SAMPLE_N = 60
SMOKE_N = 10
CEILING_USD = 0.60
MAX_TOOL_CALLS = 6
MAX_PROMPT_TOKENS = 25_000
MISS_PER_MTOK, HIT_PER_MTOK, OUT_PER_MTOK = 0.15, 0.003, 0.60

NO_TOOL_SYSTEM = (
    "You answer questions about Kubernetes. Be concise: 1-3 sentences.\n"
    "If you do not know the answer, reply exactly: NOT_IN_CORPUS"
)
TOOL_SYSTEM = (
    "You answer questions about Kubernetes. You have a search_docs tool that searches the "
    "documentation and returns up to k passages. Search when you need facts; you may "
    "search again with a different query.\n"
    "Rules:\n"
    "- Use only facts stated in retrieved passages.\n"
    "- Cite each claim with the passage id in square brackets, e.g. [concepts/pods#1].\n"
    "- Keep the answer short: 1-3 sentences.\n"
    "- If the retrieved passages do not contain the answer, reply exactly: NOT_IN_CORPUS"
)


def log(msg: str) -> None:
    print(msg, flush=True)


def load_jsonl(path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def write_jsonl(path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
        newline="\n",
    )


def usage_usd(usage: dict) -> float:
    inner = (usage or {}).get("usage") or {}
    if not inner:
        return 0.0
    miss = inner.get("prompt_cache_miss_tokens", inner.get("prompt_tokens", 0))
    return (
        miss / 1e6 * MISS_PER_MTOK
        + inner.get("prompt_cache_hit_tokens", 0) / 1e6 * HIT_PER_MTOK
        + inner.get("completion_tokens", 0) / 1e6 * OUT_PER_MTOK
    )


def spent_usd() -> float:
    total = 0.0
    for path in RUNS_DIR.glob("ablation_*.jsonl"):
        for row in load_jsonl(path):
            total += usage_usd(row.get("usage")) + usage_usd(row.get("judge_usage"))
    return total


def judge_answer(question: dict, row: dict, chunks_by_id: dict) -> tuple[dict, dict]:
    if row.get("refused"):
        return judge_mod.mechanical_verdict(question), {}
    usage: dict = {}
    messages = judge_mod.build_judge_messages(row, question, chunks_by_id)
    verdict = judge_mod.parse_verdict(chat(messages, json_mode=True, usage_out=usage))
    return verdict, usage


def run_no_tool(question: str) -> dict:
    usage: dict = {}
    content = (
        chat(
            [
                {"role": "system", "content": NO_TOOL_SYSTEM},
                {"role": "user", "content": f"Question: {question}"},
            ],
            usage_out=usage,
        )
        or ""
    ).strip()
    return {
        "answer": content,
        "refused": NOT_IN_CORPUS in content.upper(),
        "cited_ids": [],
        "hallucinated_citations": [],
        "retrieved_ids": [],
        "queries": [],
        "tool_calls": 0,
        "usage": usage,
    }


async def mcp_tool_def(client) -> dict:
    """The search_docs tool definition exactly as the MCP server publishes it."""
    tools = await client.list_tools()
    tool = next(t for t in tools if t.name == "search_docs")
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.input_schema,
        },
    }


async def run_mcp_episode(client, question: str, tool_def: dict) -> dict:
    """One capped tool-use episode whose searches go through the MCP client."""
    messages: list[dict] = [
        {"role": "system", "content": TOOL_SYSTEM},
        {"role": "user", "content": f"Question: {question}"},
    ]
    usages: list[dict] = []
    retrieved: dict[str, dict] = {}
    queries: list[str] = []
    tool_calls = 0
    prompt_tokens = 0
    answer = ""
    for _turn in range(MAX_TOOL_CALLS + 2):
        allow = tool_calls < MAX_TOOL_CALLS and prompt_tokens < MAX_PROMPT_TOKENS
        usage: dict = {}
        turn = chat_turn(messages, tools=[tool_def] if allow else None, usage_out=usage)
        usages.append(usage)
        prompt_tokens += int((usage.get("usage") or {}).get("prompt_tokens", 0))
        calls = turn.get("tool_calls") or []
        if not calls or not allow:
            answer = (turn.get("content") or "").strip()
            break
        messages.append(
            {"role": "assistant", "content": turn.get("content") or "", "tool_calls": calls}
        )
        for call in calls:
            tool_calls += 1
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            query = str(args.get("query", "")).strip()
            k = max(1, min(5, int(args.get("k") or 5)))
            res = await client.call_tool("search_docs", {"query": query, "k": k})
            hits = res.data or []
            for hit in hits:
                retrieved[hit["id"]] = hit
            queries.append(query)
            body = (
                "\n\n".join(f"[{h['id']}]\n{h['text'].strip()}" for h in hits)
                or "No passages found."
            )
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": body})
    merged = merge_usages(usages)
    ids = list(retrieved)
    return {
        "answer": answer,
        "refused": NOT_IN_CORPUS in answer.upper(),
        "cited_ids": parse_citations(answer, set(ids)),
        "hallucinated_citations": hallucinated_citations(answer, set(ids)),
        "retrieved_ids": ids,
        "queries": queries,
        "tool_calls": tool_calls,
        "usage": merged,
    }


def free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def main() -> int:
    v1 = load_jsonl(EVAL)
    scored = sorted(r["id"] for r in v1 if r.get("slice") in ("answerable", "multi_hop"))
    sample_ids = sorted(random.Random(SEED).sample(scored, SAMPLE_N))
    by_q = {r["id"]: r for r in v1}
    sample = [by_q[i] for i in sample_ids]
    paths = corpus_paths("docs")
    chunks = load_chunks(paths["chunks"])
    by_id = {c["id"]: c for c in chunks}
    log(f"sample: {SAMPLE_N} of {len(scored)} scored questions (seed {SEED})")

    # stage 1: no-tool arm
    no_tool_path = RUNS_DIR / "ablation_no-tool.jsonl"
    if not no_tool_path.exists():
        log(f"[budget] before no-tool: spent ~${spent_usd():.2f} of ${CEILING_USD:.2f}")
        rows = []
        for i, q in enumerate(sample, 1):
            row = {
                "id": q["id"],
                "slice": q["slice"],
                "arm": "ablation-no-tool",
                **run_no_tool(q["question"]),
            }
            row["verdict"], row["judge_usage"] = judge_answer(q, row, by_id)
            rows.append(row)
            if i % 15 == 0:
                log(f"  no-tool {i}/{len(sample)}")
        write_jsonl(no_tool_path, rows)
        log(f"wrote {no_tool_path}")

    # stage 2: mcp-tool arm (in-memory MCP client over the real server)
    mcp_tool_path = RUNS_DIR / "ablation_mcp-tool.jsonl"
    if not mcp_tool_path.exists():
        log(f"[budget] before mcp-tool: spent ~${spent_usd():.2f} of ${CEILING_USD:.2f}")
        if spent_usd() >= CEILING_USD:
            log("BUDGET CEILING REACHED - stopping.")
            return 1

        async def run_arm() -> list[dict]:
            mcp = create_server(keys={}, rate_capacity=1000, rate_refill=100.0)
            rows: list[dict] = []
            async with Client(mcp) as client:
                tool_def = await mcp_tool_def(client)
                for i, q in enumerate(sample, 1):
                    res = await run_mcp_episode(client, q["question"], tool_def)
                    row = {"id": q["id"], "slice": q["slice"], "arm": "ablation-mcp-tool", **res}
                    row["verdict"], row["judge_usage"] = judge_answer(q, row, by_id)
                    rows.append(row)
                    if i % 10 == 0:
                        log(f"  mcp-tool {i}/{len(sample)}")
            return rows

        write_jsonl(mcp_tool_path, asyncio.run(run_arm()))
        log(f"wrote {mcp_tool_path}")

    # stage 3: HTTP smoke through the streamable-HTTP transport with bearer auth
    smoke_path = RUNS_DIR / "ablation_http_smoke.jsonl"
    if not smoke_path.exists():
        log(f"[budget] before http smoke: spent ~${spent_usd():.2f} of ${CEILING_USD:.2f}")
        if spent_usd() >= CEILING_USD:
            log("BUDGET CEILING REACHED - stopping.")
            return 1
        token = "smoke-token"
        mcp = create_server(keys={token: "smoke"}, rate_capacity=200, rate_refill=50.0)
        port = free_port()
        server = uvicorn.Server(
            uvicorn.Config(mcp.http_app(), host="127.0.0.1", port=port, log_level="error")
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        for _ in range(200):
            if server.started:
                break
            time.sleep(0.05)

        async def run_smoke() -> list[dict]:
            transport = StreamableHttpTransport(
                f"http://127.0.0.1:{port}/mcp",
                headers={"Authorization": f"Bearer {token}"},
            )
            rows: list[dict] = []
            async with Client(transport) as client:
                tool_def = await mcp_tool_def(client)
                for q in sample[:SMOKE_N]:
                    res = await run_mcp_episode(client, q["question"], tool_def)
                    rows.append(
                        {"id": q["id"], "slice": q["slice"], "arm": "ablation-http-smoke", **res}
                    )
            return rows

        try:
            smoke_rows = asyncio.run(run_smoke())
        finally:
            server.should_exit = True
            thread.join(timeout=5)
        write_jsonl(smoke_path, smoke_rows)
        log(f"wrote {smoke_path} ({len(smoke_rows)} rows over HTTP)")

    # stage 4: export + stats + results
    arm_files = {
        "ablation-no-tool": no_tool_path,
        "ablation-mcp-tool": mcp_tool_path,
    }
    arms_rows = {arm: load_jsonl(path) for arm, path in arm_files.items()}
    export: list[dict] = []
    for arm, rows in arms_rows.items():
        for r in rows:
            totals = (r.get("usage") or {}).get("usage") or {}
            export.append(
                {
                    "arm": arm,
                    "id": r["id"],
                    "slice": r["slice"],
                    "correct": r["verdict"].get("correct") is True,
                    "refused": r["verdict"].get("refused") is True,
                    "tool_calls": r.get("tool_calls", 0),
                    "prompt_tokens": totals.get("prompt_tokens", 0),
                    "completion_tokens": totals.get("completion_tokens", 0),
                    "hallucinated": len(r.get("hallucinated_citations") or []),
                }
            )
    export.sort(key=lambda r: (r["arm"], r["id"]))
    write_jsonl(EXPORT, export)

    h7 = paired_arms("ablation-mcp-tool", "ablation-no-tool", export)
    if "boot" in h7:
        boot = h7["boot"]
        h7["ci_excludes_zero"] = not (boot["ci_low"] <= 0 <= boot["ci_high"])
        h7["supported"] = h7["p_exact"] < ALPHA and h7["ci_excludes_zero"]

    smoke_rows = load_jsonl(smoke_path)
    results = {
        "protocol": "docs/mcp_ablation_protocol_v1.md",
        "eval_file": "eval/questions.jsonl",
        "eval_sha256": hashlib.sha256(EVAL.read_bytes()).hexdigest(),
        "sample_seed": SEED,
        "sample_n": SAMPLE_N,
        "sample_ids": sample_ids,
        "caps": {"max_tool_calls": MAX_TOOL_CALLS, "max_prompt_tokens": MAX_PROMPT_TOKENS},
        "arms": {arm: summarize_arm(rows) for arm, rows in arms_rows.items()},
        "hypotheses": {"H7": h7},
        "http_smoke": {
            "n": len(smoke_rows),
            "answered": sum(1 for r in smoke_rows if r["answer"]),
            "tool_calls_total": sum(r.get("tool_calls", 0) for r in smoke_rows),
        },
        "spend_estimate_usd": round(spent_usd(), 2),
    }
    RESULTS_FILE.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    boot = h7.get("boot")
    if boot:
        log(
            f"H7: mcp-tool vs no-tool n={h7['n_shared']} delta={boot['delta']:+.4f} "
            f"CI=[{boot['ci_low']:+.4f},{boot['ci_high']:+.4f}] p_exact={h7['p_exact']:.4f} "
            f"supported={h7['supported']}"
        )
    for arm, s in results["arms"].items():
        log(
            f"{arm}: n={s['n']} correct={s['correct_rate']:.3f} refused={s['refused_rate']:.3f} "
            f"calls={s['tool_calls_mean']:.2f} tokens/correct={s['tokens_per_correct']}"
        )
    log(f"http smoke: {results['http_smoke']}")
    log(f"spend ~${results['spend_estimate_usd']} (ceiling ${CEILING_USD})")
    log(f"wrote {RESULTS_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
