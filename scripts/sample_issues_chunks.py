"""Draw the stratified chunk sample that the issues eval questions come from.

Mirrors scripts/sample_eval_chunks.py: deterministic seed, stratified draw
recorded in eval/sample_issues.json so the choice of source chunks is
auditable (questions are written only from sampled chunks - no cherry-picking).
Strata are section kinds (body | comment). Also draws a pool of body chunks
from distinct threads for the multi-hop pair drafting.

    uv run python scripts/sample_issues_chunks.py
"""

from __future__ import annotations

import json
import random
from collections import defaultdict

from retrieveval.corpus import corpus_paths, load_chunks
from retrieveval.paths import REPO_ROOT

SEED = 20261230
ALLOCATION = {"body": 60, "comment": 30}
RESERVE = {"body": 10, "comment": 6}
MULTI_HOP_POOL = 120

SAMPLE_PATH = REPO_ROOT / "eval" / "sample_issues.json"


def stratum_of(chunk: dict) -> str | None:
    heading = chunk.get("heading") or ""
    if heading == "body":
        return "body"
    if heading.startswith("comment"):
        return "comment"
    return None


def main() -> None:
    paths = corpus_paths("issues")
    chunks = load_chunks(paths["chunks"])

    pools: dict[str, list[str]] = defaultdict(list)
    body_by_thread: dict[str, str] = {}
    for c in chunks:
        stratum = stratum_of(c)
        if stratum:
            pools[stratum].append(c["id"])
        if stratum == "body" and c["doc"] not in body_by_thread:
            body_by_thread[c["doc"]] = c["id"]

    rng = random.Random(SEED)
    out: dict = {"seed": SEED, "allocation": ALLOCATION, "sample": {}, "reserve": {}}
    for stratum, n in ALLOCATION.items():
        pool = sorted(pools[stratum])
        out["sample"][stratum] = sorted(rng.sample(pool, n))
        print(f"{stratum:8s} pool {len(pool):6d} -> {n} picked")
    for stratum, n_res in RESERVE.items():
        rest = sorted(set(pools[stratum]) - set(out["sample"][stratum]))
        out["reserve"][stratum] = sorted(
            random.Random(f"{SEED}:reserve:{stratum}").sample(rest, n_res)
        )
        print(f"{stratum:8s} reserve {n_res}")

    threads = sorted(body_by_thread)
    picked_threads = sorted(rng.sample(threads, MULTI_HOP_POOL))
    out["multi_hop_pool"] = sorted(body_by_thread[t] for t in picked_threads)
    print(f"multi-hop pool: {MULTI_HOP_POOL} distinct threads")

    SAMPLE_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {SAMPLE_PATH}")


if __name__ == "__main__":
    main()
