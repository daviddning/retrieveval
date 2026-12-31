"""Interactive audit of the draft issues questions (the audit half of the
eval-authoring protocol).

Review mode: shows each question with its gold chunks and records
keep/fix/skip decisions to eval/issues_audit.jsonl. Resumable: ids with an
existing decision are skipped on rerun.

    uv run python scripts/audit_questions.py

Apply mode: writes the audited set to eval/questions_issues.jsonl (the freeze
candidate), refusing while any question is still unaudited.

    uv run python scripts/audit_questions.py --apply [--allow-unreviewed]
"""

from __future__ import annotations

import argparse
import json
import time

from retrieveval.corpus import corpus_paths, load_chunks
from retrieveval.paths import REPO_ROOT
from retrieveval.questions import apply_decisions

AUDIT_PATH = REPO_ROOT / "eval" / "issues_audit.jsonl"


def _load_jsonl(path):
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def review(draft_path, chunks_by_id: dict, decided: set[str]) -> None:
    rows = _load_jsonl(draft_path)
    pending = [r for r in rows if r["id"] not in decided]
    print(f"{len(rows)} draft questions, {len(decided)} decided, {len(pending)} to review")
    new_decisions: list[dict] = []
    for row in pending:
        print("\n" + "=" * 70)
        print(f"[{row['id']}] ({row['slice']}) {row['question']}")
        print(f"    gold: {row.get('gold_answer')}")
        for cid in row.get("relevant_chunk_ids") or []:
            text = " ".join((chunks_by_id.get(cid) or {}).get("text", "").split())
            print(f"    --- {cid}: {text[:400]}")
        if row.get("absence_check"):
            print(f"    absence term: {row['absence_check'].get('term')!r}")
        ans = input("[k]eep / [f]ix / [s]kip / [q]uit > ").strip().lower()
        if ans == "q":
            break
        if ans == "s":
            new_decisions.append({"id": row["id"], "action": "skip", "ts": time.time()})
        elif ans == "f":
            decision = {"id": row["id"], "action": "fix", "ts": time.time()}
            question = input("  fixed question (enter = unchanged): ").strip()
            gold = input("  fixed gold answer (enter = unchanged): ").strip()
            if question:
                decision["question"] = question
            if gold:
                decision["gold_answer"] = gold
            new_decisions.append(decision)
        else:
            new_decisions.append({"id": row["id"], "action": "keep", "ts": time.time()})
    if new_decisions:
        with AUDIT_PATH.open("a", encoding="utf-8") as fh:
            for decision in new_decisions:
                fh.write(json.dumps(decision, ensure_ascii=False) + "\n")
    print(f"recorded {len(new_decisions)} decisions this run")


def apply(draft_path, allow_unreviewed: bool) -> int:
    rows = _load_jsonl(draft_path)
    decisions = _load_jsonl(AUDIT_PATH)
    decided = {d["id"] for d in decisions}
    missing = [r["id"] for r in rows if r["id"] not in decided]
    if missing and not allow_unreviewed:
        print(f"{len(missing)} questions are still unaudited (first: {missing[:5]} ...)")
        print("review them first, or pass --allow-unreviewed")
        return 1
    if missing:
        print(f"--allow-unreviewed: keeping {len(missing)} unaudited questions")
    out = apply_decisions(rows, decisions)
    out_path = corpus_paths("issues")["questions"]
    out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out),
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {len(out)} audited questions to {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", default="eval/questions_issues_draft.jsonl")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--allow-unreviewed", action="store_true")
    args = parser.parse_args()
    draft_path = REPO_ROOT / args.draft

    if args.apply:
        return apply(draft_path, args.allow_unreviewed)

    paths = corpus_paths("issues")
    chunks_by_id = {c["id"]: c for c in load_chunks(paths["chunks"])}
    review(draft_path, chunks_by_id, {d["id"] for d in _load_jsonl(AUDIT_PATH)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
