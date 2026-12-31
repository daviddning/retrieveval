"""Build results/interaction_v1.json and print the corpus x system table.

Reads the tracked results files. Requires the issues-side files written by
scripts/launch_corpus2.py at experiment time.

    uv run python scripts/interaction_table.py
"""

from __future__ import annotations

import json

from retrieveval.interaction import build_interaction, render_markdown
from retrieveval.paths import REPO_ROOT

RESULTS = REPO_ROOT / "results"


def _load(name: str) -> dict | None:
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> int:
    bench_issues = _load("benchmark_issues_v1.json")
    gen_issues = _load("generation_issues_v1.json")
    scan_issues = _load("scan_issues_v1.json")
    if not (bench_issues and gen_issues and scan_issues):
        print("issues-side results missing (benchmark_issues_v1.json /")
        print("generation_issues_v1.json / scan_issues_v1.json)")
        print("run scripts/launch_corpus2.py first - the experiment has not run yet")
        return 1

    longctx = _load("longcontext_v1.json") or {}
    benchmarks = {
        "docs": _load("benchmark_v1.json")["systems"],
        "issues": bench_issues["systems"],
    }
    generations = {
        "docs": _load("generation_v1.json")["systems"],
        "issues": gen_issues["systems"],
    }
    scans = {"docs": longctx.get("scan-1m"), "issues": scan_issues}

    table = build_interaction(benchmarks, generations, scans)
    out = RESULTS / "interaction_v1.json"
    out.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(render_markdown(table))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
