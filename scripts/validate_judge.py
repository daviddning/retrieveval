"""Re-validate the LLM judge against the 20 hand-labelled answers.

Reads eval/judge_validation.jsonl (question, gold answer, system answer, human
labels) and re-judges each row with the CURRENT model. Passages are re-derived
deterministically with BM25 top-5, matching the original validation run. Writes
eval/judge_validation_v2.jsonl + judge_validation_v2_summary.json and prints
per-row agreement and the summary.

Usage: uv run python scripts/validate_judge.py
"""

from __future__ import annotations

import argparse
import json

from retrieveval.corpus import load_chunks
from retrieveval.generation import judge as judge_mod
from retrieveval.llm import chat
from retrieveval.paths import REPO_ROOT
from retrieveval.retrieval.bm25 import BM25Index


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="judge_validation_v2.jsonl")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in (REPO_ROOT / "eval" / "judge_validation.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    chunks = load_chunks()
    by_id = {c["id"]: c for c in chunks}
    bm25 = BM25Index(chunks)

    out_rows = []
    c_agree = c_n = r_agree = r_n = 0
    for row in rows:
        ids = [h.chunk_id for h in bm25.search(row["question"], 5)]
        answer_row = {
            "id": row["id"],
            "slice": row["slice"],
            "retrieved_ids": ids,
            "answer": row["answer"],
        }
        q = {
            "id": row["id"],
            "slice": row["slice"],
            "question": row["question"],
            "gold_answer": row.get("gold_answer", ""),
        }
        raw = chat(
            judge_mod.build_judge_messages(answer_row, q, by_id), json_mode=True, max_tokens=2000
        )
        verdict = judge_mod.parse_verdict(raw)
        if verdict.get("_parse_error"):
            raise RuntimeError(f"judge reply for {row['id']} did not parse: {raw[:200]!r}")

        human = row["human"]
        agree_c = None
        if "correct" in human:
            c_n += 1
            agree_c = verdict.get("correct") == human["correct"]
            c_agree += bool(agree_c)
        r_n += 1
        agree_r = verdict.get("refused") == human["refused"]
        r_agree += bool(agree_r)

        out_rows.append(
            {**row, "judge_v2": verdict, "agree_v2": {"correct": agree_c, "refused": agree_r}}
        )
        print(f"{row['id']:6s} correct_agree={agree_c} refused_agree={agree_r}")

    out_path = REPO_ROOT / "eval" / args.out
    out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows),
        encoding="utf-8",
        newline="\n",
    )
    summary = {
        "n_items": len(rows),
        "correct": {"n": c_n, "agree": c_agree, "rate": round(c_agree / c_n, 3) if c_n else None},
        "refused": {"n": r_n, "agree": r_agree, "rate": round(r_agree / r_n, 3)},
        "overall": {
            "n": c_n + r_n,
            "agree": c_agree + r_agree,
            "rate": round((c_agree + r_agree) / (c_n + r_n), 3),
        },
    }
    summary_path = REPO_ROOT / "eval" / "judge_validation_v2_summary.json"
    summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    print("wrote", out_path, "and", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
