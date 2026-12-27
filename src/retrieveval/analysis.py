"""Aggregation for the long-context study arms (v2 analysis plan).

Pure functions over judged rows (runs/judged_*.jsonl) plus the scan sidecar
(runs/meta_*.json); no API calls, fully testable offline.
"""

from __future__ import annotations

from collections import defaultdict

# DeepSeek API input price, cache MISS, off-peak (weekends are fully
# off-peak), 2026-12: $0.15 per 1M prompt tokens (cache hits are $0.003).
# Used only for reference dollars; the primary cost axis is actual tokens.
REFERENCE_USD_PER_MTOK_PROMPT = 0.15


def _tok(usage: dict | None, key: str) -> int:
    return int(((usage or {}).get("usage") or {}).get(key, 0))


def row_tokens(row: dict) -> tuple[int, int]:
    """(prompt, completion) tokens actually spent on this row (answer + judge)."""
    prompt = _tok(row.get("usage"), "prompt_tokens") + _tok(row.get("judge_usage"), "prompt_tokens")
    completion = _tok(row.get("usage"), "completion_tokens") + _tok(
        row.get("judge_usage"), "completion_tokens"
    )
    return prompt, completion


def summarize_arm(
    rows: list[dict],
    *,
    extra_prompt_per_q: int = 0,
    extra_completion_per_q: int = 0,
) -> dict:
    """One arm's headline metrics from its judged rows.

    extra_*_per_q add per-question token costs carried outside the rows
    (scan map batches, attributed from runs/meta_<arm>.json).
    """
    ans = [r for r in rows if r["slice"] in ("answerable", "multi_hop")]
    traps = [r for r in rows if r["slice"] == "trap"]
    correct = sum(1 for r in ans if r["verdict"].get("correct"))
    answered = sum(1 for r in ans if not r["verdict"].get("refused"))
    bluff = sum(1 for r in traps if r["verdict"].get("refused") is False)

    prompt = sum(row_tokens(r)[0] for r in rows) + extra_prompt_per_q * len(rows)
    completion = sum(row_tokens(r)[1] for r in rows) + extra_completion_per_q * len(rows)
    n_ans = len(ans)

    out: dict = {
        "n_answerable": n_ans,
        "n_traps": len(traps),
        "correct_rate": (correct / n_ans) if n_ans else None,
        "answered_rate": (answered / n_ans) if n_ans else None,
        "false_confidence_rate": (bluff / len(traps)) if traps else None,
        "prompt_tokens_per_q": (prompt / len(rows)) if rows else 0,
        "completion_tokens_per_q": (completion / len(rows)) if rows else 0,
        "tokens_per_correct": ((prompt + completion) / correct) if correct else None,
        "reference_prompt_usd": prompt / 1e6 * REFERENCE_USD_PER_MTOK_PROMPT,
        "n_judge_calls": sum(1 for r in rows if not r["verdict"].get("mechanical")),
        "n_mechanical_verdicts": sum(1 for r in rows if r["verdict"].get("mechanical")),
    }

    by_gold: dict[str, dict] = defaultdict(lambda: {"n": 0, "correct": 0, "refused": 0})
    for r in ans:
        present = (r.get("gold") or {}).get("gold_present")
        if present is None:
            continue
        key = "present" if present else "absent"
        by_gold[key]["n"] += 1
        by_gold[key]["correct"] += int(bool(r["verdict"].get("correct")))
        by_gold[key]["refused"] += int(bool(r["verdict"].get("refused")))
    if by_gold:
        out["by_gold_present"] = {k: dict(v) for k, v in by_gold.items()}

    by_pos: dict[str, dict] = defaultdict(lambda: {"n": 0, "correct": 0})
    for r in ans:
        if r.get("position"):
            by_pos[r["position"]]["n"] += 1
            by_pos[r["position"]]["correct"] += int(bool(r["verdict"].get("correct")))
    if by_pos:
        out["by_position"] = {k: dict(v) for k, v in by_pos.items()}

    reduce_used = sum(1 for r in rows if r.get("reduce_used"))
    if reduce_used:
        out["scan"] = {"reduce_calls": reduce_used}

    return out
