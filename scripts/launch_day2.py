"""Launch Day 2 of the long-context study (v2.2/v2.3 protocol).

Single-process, idempotent pipeline: scan-1m (whole-corpus strategy, full
150 questions, batched maps + reduce) -> the matched ~128K pair
(hybrid-k200 smart selection vs random-128k dumb selection, 75 questions
each) -> report -> analysis over all Day 1 + Day 2 arms. Skips any phase
whose judged file already exists, so relaunching never double-spends.

Run: uv run python scripts/launch_day2.py
Exit codes: 0 done / 1 step failure.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
G = [sys.executable, "-m", "retrieveval.generation"]


def log(msg: str) -> None:
    print(msg, flush=True)


def run(*args: str) -> None:
    log(f"$ {' '.join(args)}")
    if subprocess.run(args, cwd=REPO, check=False).returncode != 0:
        log(f"STEP FAILED: {' '.join(args)} - stopping chain.")
        sys.exit(1)


def judged(name: str) -> bool:
    return (RUNS / f"judged_{name}.jsonl").exists()


def main() -> int:
    if not judged("scan-1m"):
        run(*G, "answer", "--system", "scan-1m", "--workers", "6")
        run(*G, "judge", "--system", "scan-1m", "--workers", "6")
    else:
        log("scan-1m already judged, skipping")

    if not judged("hybrid-k200"):
        run(
            *G,
            "answer",
            "--system",
            "hybrid",
            "--name",
            "hybrid-k200",
            "--k",
            "200",
            "--sample-per-slice",
            "25",
            "--workers",
            "6",
        )
        run(*G, "judge", "--system", "hybrid", "--name", "hybrid-k200", "--workers", "6")
    else:
        log("hybrid-k200 already judged, skipping")

    if not judged("random-128k"):
        run(*G, "answer", "--system", "random-128k", "--sample-per-slice", "25", "--workers", "6")
        run(*G, "judge", "--system", "random-128k", "--workers", "6")
    else:
        log("random-128k already judged, skipping")

    run(*G, "report")
    run(
        sys.executable,
        str(REPO / "scripts" / "analyze_longcontext.py"),
        "--arms",
        "hybrid-5,oracle-5k,oracle-1m,scan-1m,hybrid-k200,random-128k",
    )
    log("DAY 2 COMPLETE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
