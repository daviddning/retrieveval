"""Tool-use episode runner: the model drives its own retrieval.

The model gets one tool — retrieve(query, k) — and decides when to search and
what to ask. Hard per-episode caps (pre-registered in docs/agentic_protocol_v1.md):
at most MAX_TOOL_CALLS tool calls and MAX_PROMPT_TOKENS prompt tokens across
the whole episode. Every turn is logged so the trajectory is an artifact.
"""

from __future__ import annotations

import json
import re

from ..generation.answerer import NOT_IN_CORPUS, parse_citations
from ..llm import chat_turn

MAX_TOOL_CALLS = 6
MAX_PROMPT_TOKENS = 25_000

SYSTEM = (
    "You answer questions about Kubernetes. You have a retrieve tool that searches the "
    "documentation and returns up to k passages. Search when you need facts; you may "
    "search again with a different query.\n"
    "Rules:\n"
    "- Use only facts stated in retrieved passages.\n"
    "- Cite each claim with the passage id in square brackets, e.g. [concepts/pods#1].\n"
    "- Keep the answer short: 1-3 sentences.\n"
    "- If the retrieved passages do not contain the answer, reply exactly: NOT_IN_CORPUS"
)

RETRIEVE_TOOL = {
    "type": "function",
    "function": {
        "name": "retrieve",
        "description": "Search the Kubernetes documentation and return the top passages for a query.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "search query"},
                "k": {"type": "integer", "description": "number of passages, 1-5"},
            },
            "required": ["query"],
        },
    },
}

_BRACKET_RE = re.compile(r"\[([^[\]\s]+)\]")


def hallucinated_citations(answer: str, retrieved_ids: set[str]) -> list[str]:
    """Bracketed chunk-like cites (they contain '#') that were never retrieved."""
    out: list[str] = []
    for token in _BRACKET_RE.findall(answer or ""):
        if "#" in token and token not in retrieved_ids and token not in out:
            out.append(token)
    return out


def merge_usages(usages: list[dict]) -> dict:
    """Sum the token usage blocks of several calls into one usage record."""
    totals: dict = {}
    for item in usages:
        for key, val in ((item or {}).get("usage") or {}).items():
            if isinstance(val, (int, float)):
                totals[key] = totals.get(key, 0) + val
    first = next((u for u in usages if u), {})
    return {
        "usage": totals,
        "served_model": first.get("served_model", ""),
        "provider": first.get("provider", ""),
    }


def run_episode(
    question: str,
    retriever,
    chunk_by_id: dict[str, dict],
    *,
    chat_fn=chat_turn,
    max_tool_calls: int = MAX_TOOL_CALLS,
    max_prompt_tokens: int = MAX_PROMPT_TOKENS,
) -> dict:
    """Run one capped tool-use episode for a question; return the episode row."""
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Question: {question}"},
    ]
    usages: list[dict] = []
    retrieved: dict[str, dict] = {}
    queries: list[str] = []
    steps: list[dict] = []
    tool_calls = 0
    prompt_tokens = 0
    answer = ""

    for _turn in range(max_tool_calls + 2):
        allow_tools = tool_calls < max_tool_calls and prompt_tokens < max_prompt_tokens
        usage: dict = {}
        turn = chat_fn(messages, tools=[RETRIEVE_TOOL] if allow_tools else None, usage_out=usage)
        usages.append(usage)
        turn_prompt = int((usage.get("usage") or {}).get("prompt_tokens", 0))
        prompt_tokens += turn_prompt
        step: dict = {"prompt_tokens": turn_prompt}
        calls = turn.get("tool_calls") or []
        if not calls or not allow_tools:
            answer = (turn.get("content") or "").strip()
            steps.append(step)
            break
        messages.append(
            {"role": "assistant", "content": turn.get("content") or "", "tool_calls": calls}
        )
        executed: list[dict] = []
        for call in calls:
            tool_calls += 1
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            query = str(args.get("query", "")).strip()
            k = max(1, min(5, int(args.get("k") or 5)))
            hits = [h.chunk_id for h in retriever.search(query, k)] if query else []
            for cid in hits:
                if cid in chunk_by_id:
                    retrieved[cid] = chunk_by_id[cid]
            queries.append(query)
            executed.append({"query": query, "k": k, "ids": hits})
            body = "\n\n".join(
                f"[{cid}]\n{chunk_by_id[cid]['text'].strip()}" for cid in hits if cid in chunk_by_id
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": body or "No passages found.",
                }
            )
        step["tool_calls"] = executed
        steps.append(step)

    merged = merge_usages(usages)
    retrieved_ids = list(retrieved)
    usage_totals = merged["usage"]
    return {
        "answer": answer,
        "refused": NOT_IN_CORPUS in answer.upper(),
        "cited_ids": parse_citations(answer, set(retrieved_ids)),
        "hallucinated_citations": hallucinated_citations(answer, set(retrieved_ids)),
        "retrieved_ids": retrieved_ids,
        "queries": queries,
        "tool_calls": tool_calls,
        "prompt_tokens": int(usage_totals.get("prompt_tokens", 0)),
        "completion_tokens": int(usage_totals.get("completion_tokens", 0)),
        "usage": merged,
        "steps": steps,
    }
