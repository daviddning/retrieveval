"""Sample 30 (+6 reserve) chunk pairs for the multi-hop expansion draft.

Seeded; population mirrors the v1 sampling exclusions (contributor docs and
test pages out), minus every doc that already contributes a v1 gold chunk.
Pairs come from different documents and share a distinctive technical entity.
Writes eval/multihop2_sample.json.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict

from retrieveval.corpus import corpus_paths, load_chunks
from retrieveval.paths import REPO_ROOT

SEED = 20270102
N_PRIMARY = 30
N_RESERVE = 6
ENTITY_RE = re.compile(r"--[a-z][a-z0-9-]{3,}|[A-Za-z][A-Za-z0-9_-]{7,}")
EXCLUDED = ("contribute/", "doc-contributor-tools/")


def eligible(c: dict, excluded_docs: set[str]) -> bool:
    cid = c["id"]
    if any(cid.startswith(p) for p in EXCLUDED) or "test" in cid:
        return False
    if (c.get("doc") or "") in excluded_docs:
        return False
    return 60 <= int(c.get("words") or 0) <= 600


def entity_tokens(text: str) -> set[str]:
    out = set()
    for tok in ENTITY_RE.findall(text):
        has_inner_upper = any(ch.isupper() for ch in tok[1:])
        if has_inner_upper or "_" in tok or tok.startswith("--"):
            out.add(tok)
    return out


def main() -> int:
    v1 = [
        json.loads(line)
        for line in (REPO_ROOT / "eval" / "questions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    gold_ids = {cid for r in v1 for cid in (r.get("relevant_chunk_ids") or [])}
    chunks = load_chunks(corpus_paths("docs")["chunks"])
    by_id = {c["id"]: c for c in chunks}
    excluded_docs = {by_id[cid].get("doc", "") for cid in gold_ids if cid in by_id}
    pool = [c for c in chunks if eligible(c, excluded_docs)]

    freq: dict[str, list[str]] = defaultdict(list)
    for c in pool:
        for tok in entity_tokens(c["text"]):
            freq[tok].append(c["id"])

    seen: set[tuple[str, str]] = set()
    cands: list[tuple[str, str, str]] = []
    for tok, ids in freq.items():
        if not 3 <= len(ids) <= 40:
            continue
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                if by_id[ids[i]].get("doc") == by_id[ids[j]].get("doc"):
                    continue
                key = tuple(sorted((ids[i], ids[j])))
                if key not in seen:
                    seen.add(key)
                    cands.append((ids[i], ids[j], tok))

    rng = random.Random(SEED)
    rng.shuffle(cands)
    chosen: list[dict] = []
    used: set[str] = set()
    for a, b, tok in cands:
        if a in used or b in used:
            continue
        chosen.append(
            {
                "a": a,
                "b": b,
                "shared_entity": tok,
                "a_title": by_id[a].get("title", ""),
                "b_title": by_id[b].get("title", ""),
            }
        )
        used.update((a, b))
        if len(chosen) >= N_PRIMARY + N_RESERVE:
            break

    out = {
        "seed": SEED,
        "population": len(pool),
        "excluded_v1_docs": len(excluded_docs),
        "pairs": chosen[:N_PRIMARY],
        "reserve": chosen[N_PRIMARY:],
    }
    path = REPO_ROOT / "eval" / "multihop2_sample.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"pool {len(pool)} chunks; {len(cands)} candidate pairs; wrote {path}")
    for i, p in enumerate(chosen[:N_PRIMARY], 1):
        print(f"{i:2d}. {p['a']}  +  {p['b']}   [{p['shared_entity']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
