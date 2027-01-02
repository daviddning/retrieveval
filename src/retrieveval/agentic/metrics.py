"""Arm summary + process metrics for the agentic study (descriptive)."""

from __future__ import annotations


def _tokens(usage: dict) -> tuple[int, int]:
    inner = (usage or {}).get("usage") or {}
    return int(inner.get("prompt_tokens", 0)), int(inner.get("completion_tokens", 0))


def refined_queries(queries: list[str]) -> int:
    """Later queries that differ from every earlier one (the agent changed its search)."""
    return sum(1 for i, q in enumerate(queries) if i and q not in queries[:i])


def summarize_arm(rows: list[dict]) -> dict:
    """rows: judged agentic rows (episode fields + verdict)."""
    scored = [r for r in rows if r["slice"] != "trap"]
    traps = [r for r in rows if r["slice"] == "trap"]
    n = len(scored)
    correct = sum(1 for r in scored if r["verdict"].get("correct") is True)
    refused = sum(1 for r in scored if r.get("refused") or r["verdict"].get("refused"))
    prompt = sum(_tokens(r.get("usage"))[0] for r in rows)
    completion = sum(_tokens(r.get("usage"))[1] for r in rows)
    tool_calls = [r.get("tool_calls", 0) for r in scored]
    return {
        "n": n,
        "correct": correct,
        "correct_rate": correct / n if n else 0.0,
        "refused_rate": refused / n if n else 0.0,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "tokens_per_correct": ((prompt + completion) / correct) if correct else None,
        "tool_calls_mean": (sum(tool_calls) / n) if n else 0.0,
        "refined_queries": sum(refined_queries(r.get("queries") or []) for r in scored),
        "hallucinated_citations": sum(len(r.get("hallucinated_citations") or []) for r in rows),
        "n_traps": len(traps),
        "false_confidence_rate": (
            sum(1 for r in traps if r["verdict"].get("refused", True) is False) / len(traps)
            if traps
            else None
        ),
    }
