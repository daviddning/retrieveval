"""Aggregation for the long-context study arms (v2 analysis plan).

Pure functions over judged rows (runs/judged_*.jsonl) plus the scan sidecar
(runs/meta_*.json); no API calls, fully testable offline.
"""

from __future__ import annotations

import json
from collections import defaultdict

from .stats import mcnemar_exact, paired_bootstrap_delta

# DeepSeek API off-peak rates (weekends are fully off-peak), 2026-12.
PROMPT_MISS_USD_PER_MTOK = 0.15
PROMPT_HIT_USD_PER_MTOK = 0.003
COMPLETION_USD_PER_MTOK = 0.60
# All-miss prompt-only reference; actual cache-aware estimate is emitted separately.
REFERENCE_USD_PER_MTOK_PROMPT = PROMPT_MISS_USD_PER_MTOK


def judged_files(runs_dir, corpus: str = "docs") -> list:
    """Judged run files for one study.

    The issues experiment labels its runs "issues-*"; docs studies exclude
    those so the pinned per-question export stays byte-identical once
    corpus-2 runs exist on disk.
    """
    files = sorted(runs_dir.glob("judged_*.jsonl"))
    if corpus == "issues":
        return [p for p in files if p.stem.startswith("judged_issues-")]
    return [p for p in files if not p.stem.startswith("judged_issues-")]


def read_jsonl(path) -> list[dict]:
    """Parse a JSONL file into rows, skipping blank lines."""
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _usage_counts(value: dict | None) -> tuple[int, int, int]:
    """Return prompt, cache-hit prompt, completion tokens from a usage wrapper."""
    block = (value or {}).get("usage") or {}
    prompt = int(block.get("prompt_tokens", 0))
    details = block.get("prompt_tokens_details") or {}
    hit = int(block.get("prompt_cache_hit_tokens", details.get("cached_tokens", 0)))
    miss = int(block.get("prompt_cache_miss_tokens", max(0, prompt - hit)))
    if hit + miss < prompt:
        miss += prompt - hit - miss
    return prompt, hit, miss


def _completion_tokens(value: dict | None) -> int:
    return int(((value or {}).get("usage") or {}).get("completion_tokens", 0))


def paired_arms(arm_a: str, arm_b: str, rows: list[dict]) -> dict:
    """Compare arm_a minus arm_b on their shared scored questions.

    Exact McNemar on discordant pairs plus a paired bootstrap CI — the
    shared primitive of the two pre-registered stats runners.
    """
    scored = ("answerable", "multi_hop")
    by_arm = {
        arm: {r["id"]: r for r in rows if r["arm"] == arm and r["slice"] in scored}
        for arm in (arm_a, arm_b)
    }
    shared = sorted(set(by_arm[arm_a]) & set(by_arm[arm_b]))
    a_yes = [by_arm[arm_a][q]["correct"] is True for q in shared]
    b_yes = [by_arm[arm_b][q]["correct"] is True for q in shared]
    out: dict = {"arms": [arm_a, arm_b], "n_shared": len(shared), "by_slice": {}}
    if not shared:
        out["note"] = "no shared scored questions; nothing to test"
        return out
    out["boot"] = paired_bootstrap_delta(a_yes, b_yes)
    out["discordant"] = {
        "a_only": sum(a and not b for a, b in zip(a_yes, b_yes)),
        "b_only": sum(b and not a for a, b in zip(a_yes, b_yes)),
    }
    out["p_exact"] = mcnemar_exact(out["discordant"]["a_only"], out["discordant"]["b_only"])
    for sl in scored:
        ids = [q for q in shared if by_arm[arm_a][q]["slice"] == sl]
        out["by_slice"][sl] = {
            "n": len(ids),
            "a_correct": sum(by_arm[arm_a][q]["correct"] is True for q in ids),
            "b_correct": sum(by_arm[arm_b][q]["correct"] is True for q in ids),
        }
    return out


def row_token_counts(row: dict) -> tuple[int, int, int, int]:
    """(prompt, cache-hit, cache-miss, completion) tokens for one judged row.

    Sums the answerer and judge usage blocks; the single source of truth for
    per-row token accounting (export, arm summaries, cost tables).
    """
    prompt = hit = miss = completion = 0
    for source in (row.get("usage"), row.get("judge_usage")):
        p, h, m = _usage_counts(source)
        prompt += p
        hit += h
        miss += m
        completion += _completion_tokens(source)
    return prompt, hit, miss, completion


def row_tokens(row: dict) -> tuple[int, int]:
    """(prompt, completion) tokens actually spent on this row (answer + judge)."""
    prompt, _hit, _miss, completion = row_token_counts(row)
    return prompt, completion


def summarize_arm(
    rows: list[dict],
    *,
    extra_prompt_per_q: int = 0,
    extra_completion_per_q: int = 0,
    extra_usage: dict | None = None,
) -> dict:
    """One arm's headline metrics from its judged rows.

    extra_*_per_q support estimated costs carried outside the rows.
    extra_usage adds an aggregate provider usage block (e.g. scan map batches).
    """
    ans = [r for r in rows if r["slice"] in ("answerable", "multi_hop")]
    traps = [r for r in rows if r["slice"] == "trap"]
    correct = sum(1 for r in ans if r["verdict"].get("correct"))
    answered = sum(1 for r in ans if not r["verdict"].get("refused"))
    bluff = sum(1 for r in traps if r["verdict"].get("refused") is False)

    prompt = sum(row_tokens(r)[0] for r in rows) + extra_prompt_per_q * len(rows)
    completion = sum(row_tokens(r)[1] for r in rows)
    cache_hit = 0
    cache_miss = 0
    for row in rows:
        _prompt, hit, miss, _completion = row_token_counts(row)
        cache_hit += hit
        cache_miss += miss
    extra_prompt, extra_hit, extra_miss = _usage_counts(extra_usage)
    prompt += extra_prompt
    cache_hit += extra_hit
    cache_miss += extra_miss
    completion += _completion_tokens(extra_usage)
    # Legacy per-question extras have no cache metadata; conservatively bill as misses.
    if extra_prompt_per_q:
        cache_miss += extra_prompt_per_q * len(rows)
    if extra_completion_per_q:
        completion += extra_completion_per_q * len(rows)
    n_ans = len(ans)
    estimated_billed_usd = (
        cache_hit * PROMPT_HIT_USD_PER_MTOK
        + cache_miss * PROMPT_MISS_USD_PER_MTOK
        + completion * COMPLETION_USD_PER_MTOK
    ) / 1_000_000

    out: dict = {
        "n_answerable": n_ans,
        "n_traps": len(traps),
        "correct_rate": (correct / n_ans) if n_ans else None,
        "answered_rate": (answered / n_ans) if n_ans else None,
        "false_confidence_rate": (bluff / len(traps)) if traps else None,
        "prompt_tokens_per_q": (prompt / len(rows)) if rows else 0,
        "completion_tokens_per_q": (completion / len(rows)) if rows else 0,
        "tokens_per_correct": ((prompt + completion) / correct) if correct else None,
        "prompt_cache_hit_tokens": cache_hit,
        "prompt_cache_miss_tokens": cache_miss,
        "reference_prompt_usd": prompt / 1e6 * REFERENCE_USD_PER_MTOK_PROMPT,
        "estimated_billed_usd_offpeak": estimated_billed_usd,
        "estimated_billed_usd_per_correct": (estimated_billed_usd / correct) if correct else None,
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
