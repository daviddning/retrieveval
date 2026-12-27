"""Launch Day 1 of the long-context study (v2.2 protocol).

Single-process, idempotent pipeline: wait for the free pool -> smoke ->
judge re-validation (gate >= 0.85) -> anchor hybrid-5 (full 150) ->
oracle-5k sanity (40 q, gate >= 0.85) -> oracle-1m (90 q) -> report ->
analysis snapshot. Skips any phase whose artifacts already exist, so
relaunching never double-spends calls.

Run: uv run python scripts/launch_day1.py
Exit codes: 0 done (or all phases already done) / 1 step failure /
2 gate failure / 3 pool never opened.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUMMARY = REPO / "eval" / "judge_validation_v2_summary.json"
RUNS = REPO / "runs"
PROBE_EVERY_S = 180
WAIT_FOR_POOL_S = 5 * 3600

G = [sys.executable, "-m", "retrieveval.generation"]


def log(msg: str) -> None:
    print(msg, flush=True)


def run(*args: str) -> None:
    log(f"$ {' '.join(args)}")
    if subprocess.run(args, cwd=REPO, check=False).returncode != 0:
        log(f"STEP FAILED: {' '.join(args)} - stopping chain.")
        sys.exit(1)


def pool_open_probe() -> bool:
    key = None
    for line in (REPO / ".env").read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("OPENROUTER_API_KEY="):
            key = line.strip().split("=", 1)[1].strip()
            break
    assert key, "no OPENROUTER_API_KEY in repo .env"
    payload = {
        "model": "z-ai/glm-5.3:free",
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "temperature": 0,
        "max_tokens": 2000,
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.load(resp)
        log(f"POOL OPEN | provider={data.get('provider')}")
        return True
    except urllib.error.HTTPError as exc:
        exc.read()
        return False


def judged(name: str) -> bool:
    return (RUNS / f"judged_{name}.jsonl").exists()


def main() -> int:
    # phase 0: wait for the free pool (skipped when validation already ran)
    if not SUMMARY.exists():
        log("waiting for the free pool (probe every 180s, up to 5h)...")
        deadline = time.time() + WAIT_FOR_POOL_S
        while time.time() < deadline:
            if pool_open_probe():
                break
            time.sleep(PROBE_EVERY_S)
        else:
            log("pool never opened within the window; nothing ran.")
            return 3

    # phase 1: smoke + judge re-validation (one answer call, one judge call,
    # then the 20-row validation; skipped entirely if the summary exists)
    if not SUMMARY.exists():
        from retrieveval.corpus import load_chunks
        from retrieveval.evaluation.runner import load_questions
        from retrieveval.generation import answerer
        from retrieveval.generation import judge as judge_mod
        from retrieveval.llm import chat
        from retrieveval.retrieval.bm25 import BM25Index

        chunks = load_chunks()
        by_id = {c["id"]: c for c in chunks}
        q = next(x for x in load_questions() if x["slice"] == "answerable")
        bm25 = BM25Index(chunks)
        ids = [h.chunk_id for h in bm25.search(q["question"], 5)]
        res = answerer.answer_question(q["question"], [by_id[i] for i in ids])
        log(f"smoke answer: {res['answer'][:150]}")
        assert res["answer"], "empty answer"
        row = {"id": q["id"], "slice": q["slice"], "retrieved_ids": ids, "answer": res["answer"]}
        raw = chat(judge_mod.build_judge_messages(row, q, by_id), json_mode=True, max_tokens=2000)
        verdict = judge_mod.parse_verdict(raw)
        assert "refused" in verdict, f"judge parse failed: {raw[:200]!r}"
        log("smoke ok - running judge re-validation (20 calls)")
        run(sys.executable, str(REPO / "scripts" / "validate_judge.py"))

    # phase 2: judge agreement gate
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    rate = (s.get("overall") or {}).get("rate")
    log(f"judge agreement = {rate} (gate >= 0.85)")
    if rate is None or rate < 0.85:
        log("GATE FAILED: judge agreement below 0.85 - stopping before any arm.")
        return 2

    # phase 3: anchor (full 150) -> oracle-5k sanity (gate) -> oracle-1m
    if not judged("hybrid-5"):
        run(*G, "answer", "--system", "hybrid", "--name", "hybrid-5", "--workers", "3")
        run(*G, "judge", "--system", "hybrid", "--name", "hybrid-5", "--workers", "3")

    if not judged("oracle-5k"):
        run(*G, "answer", "--system", "oracle-5k", "--sample-per-slice", "20", "--workers", "3")
        run(*G, "judge", "--system", "oracle-5k", "--workers", "3")

    rows = [
        json.loads(line)
        for line in (RUNS / "judged_oracle-5k.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ans_rows = [r for r in rows if r["slice"] != "trap"]
    cr = sum(1 for r in ans_rows if r["verdict"].get("correct")) / max(1, len(ans_rows))
    log(f"oracle-5k sanity: correct_rate {cr:.3f} on {len(ans_rows)} questions (gate >= 0.85)")
    if cr < 0.85:
        log("GATE FAILED: oracle-5k sanity below 0.85 - stopping before oracle-1m.")
        return 2

    if not judged("oracle-1m"):
        run(*G, "answer", "--system", "oracle-1m", "--sample-per-slice", "45", "--workers", "3")
        run(*G, "judge", "--system", "oracle-1m", "--workers", "3")

    # phase 4: report + analysis snapshot
    run(*G, "report")
    run(
        sys.executable,
        str(REPO / "scripts" / "analyze_longcontext.py"),
        "--arms",
        "hybrid-5,oracle-5k,oracle-1m",
    )
    log("DAY 1 COMPLETE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
