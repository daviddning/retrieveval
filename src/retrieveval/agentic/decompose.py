"""Static decomposition baseline: plan 2-3 subqueries, retrieve each, answer once."""

from __future__ import annotations

import json
import re

from ..generation import answerer
from ..llm import chat
from .loop import merge_usages

PLAN_SYSTEM = (
    "You break a Kubernetes documentation question into 2-3 short stand-alone search queries.\n"
    'Return ONLY JSON: {"subqueries": ["...", "..."]}.'
)
MAX_SUBQUERIES = 3
K_EACH = 3
MAX_PASSAGES = 8


def plan_subqueries(question: str, chat_fn=chat) -> tuple[list[str], dict]:
    usage: dict = {}
    raw = (
        chat_fn(
            [
                {"role": "system", "content": PLAN_SYSTEM},
                {"role": "user", "content": f"Question: {question}"},
            ],
            json_mode=True,
            max_tokens=200,
            usage_out=usage,
        )
        or ""
    )
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    subs: list[str] = []
    if match:
        try:
            data = json.loads(match.group(0))
            subs = [str(s).strip() for s in data.get("subqueries") or [] if str(s).strip()]
        except json.JSONDecodeError:
            pass
    return (subs[:MAX_SUBQUERIES] or [question]), usage


def run_decompose(question: str, retriever, chunk_by_id: dict[str, dict], *, chat_fn=chat) -> dict:
    """Decompose the question, retrieve k=3 per subquery, answer once (strict prompt)."""
    subs, plan_usage = plan_subqueries(question, chat_fn=chat_fn)
    union: list[dict] = []
    seen: set[str] = set()
    for sq in subs:
        for hit in retriever.search(sq, K_EACH):
            cid = hit.chunk_id
            if cid not in seen and cid in chunk_by_id:
                seen.add(cid)
                union.append(chunk_by_id[cid])
    chunks = union[:MAX_PASSAGES]
    ans = answerer.answer_question(question, chunks, chat_fn=chat_fn)
    return {
        "answer": ans["answer"],
        "refused": ans["refused"],
        "cited_ids": ans["cited_ids"],
        "hallucinated_citations": [],
        "retrieved_ids": [c["id"] for c in chunks],
        "queries": subs,
        "tool_calls": len(subs),
        "usage": merge_usages([plan_usage, ans["usage"]]),
        "steps": [{"subqueries": subs}],
    }
