"""Export per-question study rows to a tracked, recomputable artifact.

Flattens every runs/judged_*.jsonl (v1 systems + long-context arms) into one
row per (arm, question) in results/per_question_v1.jsonl, so the public repo
can recompute every aggregate and significance test offline. Prints per-arm
counts and the file's sha256.

Usage: uv run python scripts/export_per_question.py
"""

from __future__ import annotations

import hashlib
import json

from retrieveval.analysis import _completion_tokens, _usage_counts
from retrieveval.paths import REPO_ROOT

RUNS = REPO_ROOT / "runs"
OUT = REPO_ROOT / "results" / "per_question_v1.jsonl"


def to_row(arm: str, row: dict) -> dict:
    """Flatten one judged row: verdict fields + answerer/judge token usage."""
    verdict = row["verdict"]
    prompt = hit = miss = completion = 0
    for source in (row.get("usage"), row.get("judge_usage")):
        p, h, m = _usage_counts(source)
        prompt += p
        hit += h
        miss += m
        completion += _completion_tokens(source)
    out = {
        "arm": arm,
        "id": row["id"],
        "slice": row["slice"],
        "correct": verdict.get("correct"),
        "answered": verdict.get("refused") is False,
        "refused": bool(verdict.get("refused")),
        "faithful": verdict.get("faithful"),
        "citation_ok": verdict.get("citation_ok"),
        "mechanical": bool(verdict.get("mechanical")),
        "prompt_tokens": prompt,
        "cache_hit_tokens": hit,
        "cache_miss_tokens": miss,
        "completion_tokens": completion,
    }
    gold_present = (row.get("gold") or {}).get("gold_present")
    if gold_present is not None:
        out["gold_present"] = bool(gold_present)
    if row.get("position"):
        out["position"] = row["position"]
    return out


def main() -> int:
    rows = []
    for path in sorted(RUNS.glob("judged_*.jsonl")):
        arm = path.stem.removeprefix("judged_")
        text = path.read_text(encoding="utf-8")
        arm_rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        rows.extend(to_row(arm, r) for r in arm_rows)
        scored = sum(1 for r in arm_rows if r["slice"] != "trap")
        correct = sum(1 for r in arm_rows if r["verdict"].get("correct"))
        print(f"{arm:14s} rows={len(arm_rows):3d} scored={scored:3d} correct={correct:3d}")

    rows.sort(key=lambda r: (r["arm"], r["id"]))
    OUT.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
        newline="\n",
    )
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"\nwrote {len(rows)} rows to {OUT}")
    print(f"sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
