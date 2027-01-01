"""Run the pre-registered corpus-2 comparisons (docs/stats_plan_issues_v1.md).

Deterministic (seed 88). Writes results/stats_issues_v1.json. Runs after the
corpus-2 experiment and `scripts/export_per_question.py --corpus issues`.

Usage: uv run python scripts/run_stats_issues.py
"""

from __future__ import annotations

import hashlib
import json

from retrieveval.analysis import paired_arms, read_jsonl
from retrieveval.paths import REPO_ROOT
from retrieveval.stats import ALPHA, N_BOOT, SEED, holm

EXPORT = REPO_ROOT / "results" / "per_question_issues_v1.jsonl"
OUT = REPO_ROOT / "results" / "stats_issues_v1.json"


def main() -> int:
    rows = read_jsonl(EXPORT)
    h3 = paired_arms("issues-hybrid", "issues-dense", rows)
    h4 = paired_arms("issues-hybrid", "issues-scan-1m", rows)
    available = [h for h in (h3, h4) if "p_exact" in h]
    for h, p in zip(available, holm([h["p_exact"] for h in available])):
        h["p_holm"] = p
    for h in (h3, h4):
        if "boot" not in h:
            continue
        boot = h["boot"]
        h["ci_excludes_zero"] = not (boot["ci_low"] <= 0 <= boot["ci_high"])
        h["supported"] = h["p_holm"] < ALPHA and h["ci_excludes_zero"]

    out = {
        "pre_registration": "docs/stats_plan_issues_v1.md",
        "export_sha256": hashlib.sha256(EXPORT.read_bytes()).hexdigest(),
        "seed": SEED,
        "n_boot": N_BOOT,
        "alpha": ALPHA,
        "hypotheses": {"H3": h3, "H4": h4},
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
