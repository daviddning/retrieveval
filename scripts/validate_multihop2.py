"""Validate a multi-hop question file against the labelling protocol.

Checks: schema, chunk existence, subclaim grounding structure (both gold
chunks covered), question verbatim-leak (no >=6-token contiguous overlap with
the gold chunks), question duplicates (token Jaccard), id uniqueness.

Usage: uv run python scripts/validate_multihop2.py eval/questions_multihop60.jsonl
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from retrieveval.corpus import corpus_paths, load_chunks

TOKEN_RE = re.compile(r"[a-z0-9]+")
REQUIRED = (
    "id",
    "slice",
    "doc_type",
    "question",
    "answerable",
    "gold_answer",
    "relevant_chunk_ids",
    "subclaims",
)


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def lcs_len(a: list[str], b: list[str]) -> int:
    """Longest common contiguous token run."""
    best = 0
    prev = [0] * (len(b) + 1)
    for tok in a:
        cur = [0] * (len(b) + 1)
        for j, other in enumerate(b, 1):
            if tok == other:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def main() -> int:
    path = Path(sys.argv[1])
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    chunks = {c["id"]: c for c in load_chunks(corpus_paths("docs")["chunks"])}
    v1 = [
        json.loads(line)
        for line in Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    problems: list[str] = []
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids):
        problems.append("duplicate ids")

    for r in rows:
        rid = r.get("id")
        for key in REQUIRED:
            if key not in r:
                problems.append(f"{rid}: missing {key}")
        if r.get("slice") != "multi_hop" or r.get("answerable") is not True:
            problems.append(f"{rid}: slice/answerable")
        rel = r.get("relevant_chunk_ids") or []
        if len(rel) != 2 or any(c not in chunks for c in rel):
            problems.append(f"{rid}: relevant_chunk_ids bad: {rel}")
            continue
        subs = r.get("subclaims") or []
        covered = {c for s in subs for c in s.get("gold_chunk_ids", [])}
        if len(subs) != 2 or not set(rel) <= covered or any(not s.get("text") for s in subs):
            problems.append(f"{rid}: subclaims do not cover both chunks")
        qt = tokens(r["question"])
        for cid in rel:
            run = lcs_len(qt, tokens(chunks[cid]["text"]))
            if run >= 6:
                problems.append(f"{rid}: question/chunk overlap {run} tokens with {cid}")

    qsets = {r["id"]: set(tokens(r["question"])) for r in rows}
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            jac = jaccard(qsets[a], qsets[b])
            if jac >= 0.5:
                problems.append(f"near-duplicate {a}~{b} jaccard={jac:.2f}")
    for rid in ids:
        for vrow in v1:
            if vrow["id"] == rid:
                continue
            jac = jaccard(qsets[rid], set(tokens(vrow["question"])))
            if jac >= 0.5:
                problems.append(f"near-duplicate {rid}~v1:{vrow['id']} jaccard={jac:.2f}")

    print(f"rows: {len(rows)}")
    if problems:
        print(f"problems ({len(problems)}):")
        for p in problems:
            print(" -", p)
        return 1
    print("clean: schema, grounding, leak (>=6 tokens), duplicates OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
