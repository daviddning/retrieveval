"""Run the pre-registered comparisons (docs/stats_plan_v1.md) over the export.

Deterministic (seed 88). Writes results/stats_v1.json.

Usage: uv run python scripts/run_stats.py
"""

from __future__ import annotations

import hashlib
import json

from retrieveval.analysis import paired_arms, read_jsonl
from retrieveval.paths import REPO_ROOT
from retrieveval.stats import ALPHA, N_BOOT, SEED, holm

EXPORT = REPO_ROOT / "results" / "per_question_v1.jsonl"
OUT = REPO_ROOT / "results" / "stats_v1.json"
SCORED = ("answerable", "multi_hop")


def arm_summary(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["slice"] in SCORED]
    traps = [r for r in rows if r["slice"] == "trap"]
    correct = sum(1 for r in scored if r["correct"] is True)
    answered = sum(1 for r in scored if r["answered"])
    bluffs = sum(1 for r in traps if r["answered"])
    n = len(rows)

    def mean(field: str) -> float:
        return sum(r[field] for r in rows) / n if n else 0.0

    return {
        "n_rows": n,
        "n_scored": len(scored),
        "n_traps": len(traps),
        "correct": correct,
        "correct_rate": correct / len(scored) if scored else None,
        "answered_rate": answered / len(scored) if scored else None,
        "refusal_rate": 1 - answered / len(scored) if scored else None,
        "n_trap_bluffs": bluffs,
        "false_confidence_rate": bluffs / len(traps) if traps else None,
        "n_mechanical": sum(1 for r in rows if r["mechanical"]),
        "mean_prompt_tokens": mean("prompt_tokens"),
        "mean_cache_hit_tokens": mean("cache_hit_tokens"),
        "mean_cache_miss_tokens": mean("cache_miss_tokens"),
        "mean_completion_tokens": mean("completion_tokens"),
    }


def main() -> int:
    rows = read_jsonl(EXPORT)
    arms = {
        arm: arm_summary([r for r in rows if r["arm"] == arm])
        for arm in sorted({r["arm"] for r in rows})
    }
    h1 = paired_arms("hybrid-5", "scan-1m", rows)
    h2 = paired_arms("hybrid-k200", "random-128k", rows)
    available = [h for h in (h1, h2) if "p_exact" in h]
    for h, p in zip(available, holm([h["p_exact"] for h in available])):
        h["p_holm"] = p
    for h in (h1, h2):
        if "boot" not in h:
            continue
        boot = h["boot"]
        h["ci_excludes_zero"] = not (boot["ci_low"] <= 0 <= boot["ci_high"])
        h["supported"] = h["p_holm"] < ALPHA and h["ci_excludes_zero"]

    out = {
        "pre_registration": "docs/stats_plan_v1.md",
        "export_sha256": hashlib.sha256(EXPORT.read_bytes()).hexdigest(),
        "seed": SEED,
        "n_boot": N_BOOT,
        "alpha": ALPHA,
        "arms": arms,
        "hypotheses": {"H1": h1, "H2": h2},
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name, h in out["hypotheses"].items():
        if "boot" not in h:
            print(f"{name}: {h.get('note', 'skipped')}")
            continue
        b = h["boot"]
        print(
            f"{name}: {' vs '.join(h['arms'])} n={h['n_shared']} "
            f"delta={b['delta']:+.4f} CI=[{b['ci_low']:+.4f},{b['ci_high']:+.4f}] "
            f"p_exact={h['p_exact']:.4f} p_holm={h['p_holm']:.4f} "
            f"supported={h['supported']}"
        )
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
