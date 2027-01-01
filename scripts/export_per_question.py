"""Export per-question study rows to a tracked, recomputable artifact.

Flattens one study's runs/judged_*.jsonl into one row per (arm, question),
so the public repo can recompute every aggregate and significance test
offline. Prints per-arm counts and the file's sha256.

Usage: uv run python scripts/export_per_question.py [--corpus docs|issues]
"""

from __future__ import annotations

import argparse
import hashlib
import json

from retrieveval.analysis import judged_files, read_jsonl, row_token_counts
from retrieveval.paths import REPO_ROOT

RUNS = REPO_ROOT / "runs"
OUTS = {
    "docs": REPO_ROOT / "results" / "per_question_v1.jsonl",
    "issues": REPO_ROOT / "results" / "per_question_issues_v1.jsonl",
}


def to_row(arm: str, row: dict) -> dict:
    """Flatten one judged row: verdict fields + answerer/judge token usage.

    `answered` is strict (verdict.refused is False); every row in the frozen
    study carries an explicit refused verdict, so it matches the loose
    definition in analysis.summarize_arm on this data.
    """
    verdict = row["verdict"]
    prompt, hit, miss, completion = row_token_counts(row)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="docs", choices=["docs", "issues"])
    args = parser.parse_args()
    out_path = OUTS[args.corpus]
    rows = []
    for path in judged_files(RUNS, args.corpus):
        arm = path.stem.removeprefix("judged_")
        arm_rows = read_jsonl(path)
        rows.extend(to_row(arm, r) for r in arm_rows)
        scored = sum(1 for r in arm_rows if r["slice"] != "trap")
        correct = sum(1 for r in arm_rows if r["verdict"].get("correct"))
        print(f"{arm:14s} rows={len(arm_rows):3d} scored={scored:3d} correct={correct:3d}")

    rows.sort(key=lambda r: (r["arm"], r["id"]))
    out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
        newline="\n",
    )
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"\nwrote {len(rows)} rows to {out_path}")
    print(f"sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
