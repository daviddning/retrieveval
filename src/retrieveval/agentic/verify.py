"""Subclaim verification: is each reference subclaim supported by the arm's passages?"""

from __future__ import annotations

import json
import re

from ..llm import chat

VERIFY_SYSTEM = (
    "You check whether a subclaim is supported by the provided documentation passages.\n"
    'Return ONLY JSON: {"supported": true if a passage states or directly entails the '
    'subclaim, else false, "evidence_ids": [passage ids that support it]}.'
)
MAX_VERIFY_PASSAGES = 8


def verify_subclaim(text: str, passages: list[dict], chat_fn=chat) -> dict:
    usage: dict = {}
    body = "\n\n".join(f"[{c['id']}]\n{c['text'].strip()}" for c in passages[:MAX_VERIFY_PASSAGES])
    raw = (
        chat_fn(
            [
                {"role": "system", "content": VERIFY_SYSTEM},
                {
                    "role": "user",
                    "content": f"Subclaim: {text}\n\nPassages:\n{body}\n\nIs the subclaim supported?",
                },
            ],
            json_mode=True,
            max_tokens=200,
            usage_out=usage,
        )
        or ""
    )
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    data: dict = {}
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = {}
    return {
        "supported": data.get("supported") is True,
        "evidence_ids": [str(e) for e in data.get("evidence_ids") or []],
        "usage": usage,
    }


def subclaim_coverage(question: dict, retrieved_chunks: list[dict], chat_fn=chat) -> dict:
    """Share of the question's reference subclaims that the arm's passages support."""
    verdicts = []
    for sub in question.get("subclaims") or []:
        v = verify_subclaim(sub["text"], retrieved_chunks, chat_fn=chat_fn)
        verdicts.append(
            {
                "text": sub["text"],
                "supported": v["supported"],
                "evidence_ids": v["evidence_ids"],
                "usage": v["usage"],
            }
        )
    n = len(verdicts)
    k = sum(1 for v in verdicts if v["supported"] is True)
    return {"n": n, "supported": k, "rate": (k / n) if n else 0.0, "verdicts": verdicts}
