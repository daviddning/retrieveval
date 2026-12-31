"""Cross-judge panel: a second LLM re-grades a sample of graded answers.

Part 1: the 20 hand-labelled validation rows (eval/judge_validation_v2.jsonl),
passages re-derived deterministically with BM25 top-5 (same as validate_judge.py).
Part 2: seed-88 stratified sample of up to 15 non-mechanical judged rows per arm
from {hybrid-5, scan-1m, hybrid-k200, random-128k}, re-judged with the identical
prompt (retrieveval.generation.judge.build_judge_messages).

Second judge: z-ai/glm-5.3-flash via OpenRouter (paid; the :free route was
saturated upstream — see the amendment in docs/stats_plan_v1.md). Idempotent:
rows already judged in the output file are skipped, so a rerun resumes.

Usage: uv run python scripts/judge_panel.py [--provider openrouter]
                                       [--model z-ai/glm-5.3-flash]
"""

from __future__ import annotations

import argparse
import json
import random

from retrieveval.corpus import load_chunks
from retrieveval.generation import judge as judge_mod
from retrieveval.llm import chat
from retrieveval.paths import REPO_ROOT
from retrieveval.retrieval.bm25 import BM25Index
from retrieveval.stats import cohens_kappa

EVAL = REPO_ROOT / "eval"
RUNS = REPO_ROOT / "runs"
OUT = EVAL / "judge_panel_v1.jsonl"
SUMMARY = EVAL / "judge_panel_v1_summary.json"
STUDY_ARMS = ("hybrid-5", "scan-1m", "hybrid-k200", "random-128k")
PER_ARM = 15
SEED = 88


def _jsonl(path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _agree(pairs: list) -> dict:
    """Agreement rate over pairs where both sides have a label."""
    vals = [(a, b) for a, b in pairs if a is not None and b is not None]
    n = len(vals)
    agree = sum(a == b for a, b in vals)
    return {"n": n, "agree": agree, "rate": round(agree / n, 3) if n else None}


def _kappa(pairs: list) -> float | None:
    a = [x for x, y in pairs if x is not None and y is not None]
    b = [y for x, y in pairs if x is not None and y is not None]
    return round(cohens_kappa(a, b), 3) if a else None


def build_jobs(done: set[str], by_id: dict) -> list[dict]:
    questions = {q["id"]: q for q in _jsonl(EVAL / "questions.jsonl")}
    bm25 = BM25Index(list(by_id.values()))

    jobs = []
    for row in _jsonl(EVAL / "judge_validation_v2.jsonl"):
        key = f"validation:{row['id']}"
        if key in done:
            continue
        ids = [h.chunk_id for h in bm25.search(row["question"], 5)]
        jobs.append(
            {
                "key": key,
                "source": "validation",
                "arm": None,
                "answer_row": {
                    "id": row["id"],
                    "slice": row["slice"],
                    "retrieved_ids": ids,
                    "answer": row["answer"],
                },
                "question": {
                    "id": row["id"],
                    "slice": row["slice"],
                    "question": row["question"],
                    "gold_answer": row.get("gold_answer", ""),
                },
                "primary": row.get("judge_v2") or row.get("judge"),
                "human": row.get("human"),
            }
        )

    rng = random.Random(SEED)
    for arm in STUDY_ARMS:
        candidates = [
            r for r in _jsonl(RUNS / f"judged_{arm}.jsonl") if not r["verdict"].get("mechanical")
        ]
        for row in rng.sample(candidates, min(PER_ARM, len(candidates))):
            key = f"{arm}:{row['id']}"
            if key in done:
                continue
            jobs.append(
                {
                    "key": key,
                    "source": "study",
                    "arm": arm,
                    "answer_row": row,  # judged row: answer + judge_ids/retrieved_ids
                    "question": questions[row["id"]],
                    "primary": row["verdict"],
                    "human": None,
                }
            )
    return jobs


def summarize(rows: list[dict], args, n_fail: int) -> dict:
    val = [r for r in rows if r["source"] == "validation"]
    study = [r for r in rows if r["source"] == "study"]
    return {
        "second_judge": {"provider": args.provider, "model": args.model},
        "n_rows": len(rows),
        "failed_last_run": n_fail,
        "validation_vs_human": {
            "correct": _agree(
                [(r["second"].get("correct"), (r["human"] or {}).get("correct")) for r in val]
            ),
            "refused": _agree(
                [(r["second"].get("refused"), (r["human"] or {}).get("refused")) for r in val]
            ),
            "kappa_refused": _kappa(
                [(r["second"].get("refused"), (r["human"] or {}).get("refused")) for r in val]
            ),
        },
        "validation_vs_primary": {
            "correct": _agree(
                [(r["second"].get("correct"), (r["primary"] or {}).get("correct")) for r in val]
            ),
            "refused": _agree(
                [(r["second"].get("refused"), (r["primary"] or {}).get("refused")) for r in val]
            ),
        },
        "study_vs_primary": {
            "correct": _agree(
                [(r["second"].get("correct"), r["primary"].get("correct")) for r in study]
            ),
            "refused": _agree(
                [(r["second"].get("refused"), r["primary"].get("refused")) for r in study]
            ),
            "kappa_correct": _kappa(
                [(r["second"].get("correct"), r["primary"].get("correct")) for r in study]
            ),
            "kappa_refused": _kappa(
                [(r["second"].get("refused"), r["primary"].get("refused")) for r in study]
            ),
        },
        "per_arm": {arm: sum(1 for r in study if r["arm"] == arm) for arm in STUDY_ARMS},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="openrouter")
    ap.add_argument("--model", default="z-ai/glm-5.3-flash")
    args = ap.parse_args()

    rows = _jsonl(OUT) if OUT.exists() else []
    done = {r["key"] for r in rows}
    by_id = {c["id"]: c for c in load_chunks()}
    jobs = build_jobs(done, by_id)
    print(f"{len(rows)} done, {len(jobs)} to judge")

    n_fail = 0
    for i, job in enumerate(jobs):
        messages = judge_mod.build_judge_messages(job["answer_row"], job["question"], by_id)
        try:
            usage = {}
            raw = chat(
                messages,
                provider=args.provider,
                model=args.model,
                json_mode=True,
                max_tokens=2000,
                max_rate_limit_retries=8,
                usage_out=usage,
            )
            second = judge_mod.parse_verdict(raw)
        except RuntimeError as exc:
            n_fail += 1
            print(f"[{i + 1}/{len(jobs)}] {job['key']} FAILED: {str(exc)[:100]}")
            continue
        if second.get("_parse_error"):
            n_fail += 1
            print(f"[{i + 1}/{len(jobs)}] {job['key']} parse error: {str(second['raw'])[:100]}")
            continue
        rows.append(
            {
                "key": job["key"],
                "source": job["source"],
                "arm": job["arm"],
                "id": job["answer_row"]["id"],
                "slice": job["question"]["slice"],
                "human": job["human"],
                "primary": job["primary"],
                "second": second,
                "model": usage.get("served_model"),
                "provider": usage.get("provider"),
                "second_usage": usage.get("usage"),
            }
        )
        OUT.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
            newline="\n",
        )
        print(f"[{i + 1}/{len(jobs)}] {job['key']} ok")

    summary = summarize(rows, args, n_fail)
    SUMMARY.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    print("wrote", OUT, "and", SUMMARY)
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
