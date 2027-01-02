"""Blind re-answer pass (protocol step 4) for the frozen issues eval set.

Re-answers every scored question from its gold chunk(s) alone, then asks the
model whether its own reply matches the gold answer. Mismatches are printed
and written for review (fix via the audit log, re-apply, rerun).

    uv run python scripts/reanswer_check.py
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from retrieveval.corpus import corpus_paths, load_chunks
from retrieveval.llm import chat

ANSWER_SYSTEM = (
    "You answer questions using ONLY the provided passages. Be brief and specific.\n"
    "If the passages do not contain the answer, reply exactly: NOT_IN_CORPUS"
)
COMPARE_SYSTEM = (
    "You compare a candidate answer against a gold answer for the same question.\n"
    'Return ONLY JSON: {"match": true if the candidate gives the same fact as the gold '
    'answer in meaning, else false, "reason": "one short sentence"}.'
)

OUT = "eval/reanswer_check_v1.jsonl"


def parse_compare(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not match:
        return {"match": None, "reason": "unparseable compare reply"}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"match": None, "reason": "unparseable compare reply"}
    return {"match": data.get("match"), "reason": str(data.get("reason", ""))}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="issues", choices=["docs", "issues"])
    parser.add_argument("--questions", default=None)
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()
    paths = corpus_paths(args.corpus)
    chunks = {c["id"]: c for c in load_chunks(paths["chunks"])}
    qpath = Path(args.questions) if args.questions else paths["questions"]
    out_path = Path(args.out)
    text = qpath.read_text(encoding="utf-8")
    questions = [json.loads(line) for line in text.splitlines() if line.strip()]
    scored = [q for q in questions if q.get("slice") in ("answerable", "multi_hop")]

    rows = []
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows.append(row)
                done.add(row["id"])
    mismatches = [r["id"] for r in rows if r.get("match") is not True]
    if done:
        print(f"resuming: {len(done)} already checked")
    for i, q in enumerate(scored, 1):
        if q["id"] in done:
            continue
        passages = "\n\n".join(
            f"Passage [{cid}]\n{chunks[cid]['text'].strip()}" for cid in q["relevant_chunk_ids"]
        )
        user = f"Passages:\n{passages}\n\nQuestion: {q['question']}\n\nAnswer from these passages."
        candidate = (
            chat(
                [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": user}],
                max_tokens=300,
            )
            or ""
        ).strip()
        raw = chat(
            [
                {"role": "system", "content": COMPARE_SYSTEM},
                {
                    "role": "user",
                    "content": f"Question: {q['question']}\nGold answer: {q['gold_answer']}\n"
                    f"Candidate answer: {candidate}",
                },
            ],
            json_mode=True,
            max_tokens=300,
        )
        verdict = parse_compare(raw)
        row = {
            "id": q["id"],
            "slice": q["slice"],
            "candidate": candidate,
            "match": verdict["match"],
            "reason": verdict["reason"],
        }
        rows.append(row)
        with open(out_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if verdict["match"] is not True:
            mismatches.append(q["id"])
            print(f"{q['id']} MISMATCH: {verdict['reason']}")
        if i % 20 == 0:
            print(f"  {i}/{len(scored)} checked", flush=True)

    summary = {
        "n": len(scored),
        "matches": len(scored) - len(mismatches),
        "mismatches": mismatches,
    }
    print(json.dumps(summary))
    print(f"wrote {out_path}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
