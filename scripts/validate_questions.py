"""Validate a questions file against its corpus (the pre-freeze battery).

Checks (from the labeling protocol): schema + slice counts, verbatim leaks,
near-duplicate questions, trap absence terms. Schema and absence failures
exit 1; leak flags are reported for review (exact-token asks are the
documented exception).

    uv run python scripts/validate_questions.py eval/questions_issues_draft.jsonl --corpus issues
"""

from __future__ import annotations

import argparse
import json

from retrieveval.corpus import corpus_paths, load_chunks
from retrieveval.paths import REPO_ROOT
from retrieveval.questions import absence_flags, duplicate_pairs, leak_flags, schema_errors

EXPECTED_SLICES = {"answerable": 90, "multi_hop": 30, "trap": 30}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", help="questions jsonl, relative to the repo root")
    parser.add_argument("--corpus", default="docs", choices=["docs", "issues"])
    args = parser.parse_args()

    paths = corpus_paths(args.corpus)
    chunks = load_chunks(paths["chunks"])
    by_id = {c["id"]: c for c in chunks}
    question_path = REPO_ROOT / args.questions
    rows = [
        json.loads(line)
        for line in question_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    print(f"{len(rows)} questions vs {len(chunks)} chunks ({args.corpus})")
    hard = False

    errors = schema_errors(rows, set(by_id), expected=EXPECTED_SLICES)
    print(f"\nschema errors ({len(errors)}):")
    for e in errors:
        print("  ", e)
    hard = hard or bool(errors)

    absent = absence_flags(rows, chunks)
    print(f"\nabsence violations ({len(absent)}):")
    for a in absent:
        print("  ", a)
    hard = hard or bool(absent)

    leaks = leak_flags(rows, by_id)
    print(f"\nleak flags for review ({len(leaks)}; exact-token asks are permitted):")
    for f in leaks:
        print("  ", f)

    dups = duplicate_pairs(rows)
    print(f"\nnear-duplicate pairs for review ({len(dups)}):")
    for d in dups:
        print("  ", d)

    print("\nresult:", "FAIL" if hard else "OK (review the flags above before freezing)")
    return 1 if hard else 0


if __name__ == "__main__":
    raise SystemExit(main())
