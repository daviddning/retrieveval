"""Aggregate the judged long-context arms into results/longcontext_v1.json + a table.

Usage: uv run python scripts/analyze_longcontext.py [--arms hybrid-5,scan-1m,...]
"""

from __future__ import annotations

import argparse
import json

from retrieveval.analysis import summarize_arm
from retrieveval.paths import REPO_ROOT, RUNS_DIR

DEFAULT_ARMS = [
    "hybrid-5",
    "oracle-5k",
    "scan-1m",
    "oracle-1m",
    "hybrid-k50",
    "hybrid-k200",
    "random-128k",
    "random-1m",
    "random-32k",
    "random-512k",
]


def load_rows(name: str) -> list[dict] | None:
    path = RUNS_DIR / f"judged_{name}.jsonl"
    if not path.exists():
        return None
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def map_usage(arm: str) -> dict:
    """Aggregate usage for scan map batches, which is stored in a sidecar."""
    meta_path = RUNS_DIR / f"meta_{arm}.json"
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return meta.get("map_usage_total") or {}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    args = parser.parse_args()

    out: dict[str, dict] = {}
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        rows = load_rows(arm)
        if not rows:
            print(f"{arm}: no judged file, skipping")
            continue
        out[arm] = summarize_arm(rows, extra_usage=map_usage(arm))

    results_path = REPO_ROOT / "results" / "longcontext_v1.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print("wrote", results_path)

    def fmt(value, spec: str) -> str:
        return format(value, spec) if value is not None else "-"

    print(
        f"{'arm':14s} {'n':>4s} {'traps':>6s} {'correct':>8s} {'answered':>9s} "
        f"{'falseconf':>10s} {'toks/q':>9s} {'toks/correct':>13s} {'est $':>9s} {'$ / correct':>12s}"
    )
    for arm, s in out.items():
        tpc = fmt(s["tokens_per_correct"], ".0f")
        usd = fmt(s["estimated_billed_usd_offpeak"], ".3f")
        usdpc = fmt(s["estimated_billed_usd_per_correct"], ".4f")
        print(
            f"{arm:14s} {s['n_answerable']:4d} {s['n_traps']:6d} "
            f"{fmt(s['correct_rate'], '8.3f')} {fmt(s['answered_rate'], '9.3f')} "
            f"{fmt(s['false_confidence_rate'], '10.3f')} "
            f"{fmt(s['prompt_tokens_per_q'], '9.0f')} {tpc:>13s} {usd:>9s} {usdpc:>12s}"
        )
    print(
        "logged arms total: "
        f"estimated billed=${sum(s['estimated_billed_usd_offpeak'] for s in out.values()):.4f} "
        f"cache-hit prompt tokens={sum(s['prompt_cache_hit_tokens'] for s in out.values()):,} "
        f"cache-miss prompt tokens={sum(s['prompt_cache_miss_tokens'] for s in out.values()):,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
