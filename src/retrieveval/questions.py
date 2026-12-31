"""Pre-freeze checks from the labeling protocol (eval/README.md).

Pure functions over question rows; scripts/validate_questions.py is the CLI
wrapper, and the frozen-file gate test re-uses schema_errors in CI.
"""

from __future__ import annotations

from collections import Counter

_REQUIRED_FIELDS = ("id", "slice", "question", "answerable", "relevant_chunk_ids")
_SCORED_SLICES = ("answerable", "multi_hop")


def _tokens(text: str) -> list[str]:
    return text.lower().replace("/", " ").replace("-", " ").split()


def longest_common_run(a: list[str], b: list[str]) -> int:
    """Longest contiguous token run shared by two token lists."""
    best = 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def schema_errors(
    rows: list[dict],
    valid_ids: set[str],
    expected: dict[str, int] | None = None,
) -> list[str]:
    """Hard schema violations: field shape, chunk ids, slice rules, counts."""
    errors: list[str] = []
    counts: Counter = Counter()
    for row in rows:
        rid = row.get("id", "?")
        counts[row.get("slice", "?")] += 1
        for field in _REQUIRED_FIELDS:
            if field not in row:
                errors.append(f"{rid}: missing field {field!r}")
        if not (row.get("question") or "").strip():
            errors.append(f"{rid}: empty question")
        sl = row.get("slice")
        if sl in _SCORED_SLICES and not (row.get("gold_answer") or "").strip():
            errors.append(f"{rid}: empty gold_answer")
        rel = row.get("relevant_chunk_ids") or []
        unknown = [c for c in rel if c not in valid_ids]
        if unknown:
            errors.append(f"{rid}: unknown chunk ids {unknown}")
        sl = row.get("slice")
        if sl in _SCORED_SLICES:
            if not row.get("answerable"):
                errors.append(f"{rid}: {sl} slice must be answerable")
            if not rel:
                errors.append(f"{rid}: {sl} slice needs relevant_chunk_ids")
        elif sl == "trap":
            if row.get("answerable"):
                errors.append(f"{rid}: trap must be answerable=false")
            if rel:
                errors.append(f"{rid}: trap must not carry relevant_chunk_ids")
            if not (row.get("absence_check") or {}).get("term"):
                errors.append(f"{rid}: trap needs absence_check with a term")
        else:
            errors.append(f"{rid}: unknown slice {sl!r}")
    _multi_hop_defects(rows, errors)
    if expected:
        for sl, n in expected.items():
            if counts.get(sl, 0) != n:
                errors.append(f"slice count: {sl} expected {n}, got {counts.get(sl, 0)}")
    return errors


def _multi_hop_defects(rows: list[dict], errors: list[str]) -> None:
    """Multi-hop needs gold chunks from two different threads."""
    for row in rows:
        if row.get("slice") != "multi_hop":
            continue
        rel = row.get("relevant_chunk_ids") or []
        docs = {rid.rsplit("#", 1)[0] for rid in rel}
        if len(docs) < 2:
            errors.append(
                f"{row.get('id', '?')}: multi_hop needs chunks from two different threads"
            )


def leak_flags(rows: list[dict], chunks_by_id: dict[str, dict], max_run: int = 5) -> list[str]:
    """Questions copying a >max_run token run from a gold chunk (soft flag)."""
    flags: list[str] = []
    for row in rows:
        if row.get("slice") == "trap":
            continue
        qtok = _tokens(row.get("question") or "")
        for cid in row.get("relevant_chunk_ids") or []:
            ctok = _tokens((chunks_by_id.get(cid) or {}).get("text") or "")
            run = longest_common_run(qtok, ctok)
            if run > max_run:
                flags.append(f"{row.get('id')}: {run}-token copy from {cid}")
    return flags


def duplicate_pairs(rows: list[dict], threshold: float = 0.7) -> list[str]:
    """Near-duplicate question pairs by token-set Jaccard (soft flag)."""
    flags: list[str] = []
    token_sets = [(row.get("id"), set(_tokens(row.get("question") or ""))) for row in rows]
    for i in range(len(token_sets)):
        id_a, set_a = token_sets[i]
        for id_b, set_b in token_sets[i + 1 :]:
            if not set_a or not set_b:
                continue
            j = len(set_a & set_b) / len(set_a | set_b)
            if j >= threshold:
                flags.append(f"{id_a} ~ {id_b}: jaccard {j:.2f}")
    return flags


def apply_decisions(rows: list[dict], decisions: list[dict]) -> list[dict]:
    """Map audit decisions onto draft rows: keep / fix / skip, last decision wins.

    Rows with no decision are kept by the mapping; the audit CLI enforces
    full-coverage before writing the frozen file.
    """
    by_id = {row["id"]: row for row in rows}
    state: dict[str, dict | None] = {}
    for d in decisions:
        rid = d.get("id")
        if rid not in by_id:
            continue
        action = d.get("action")
        if action == "skip":
            state[rid] = None
        elif action == "fix":
            row = dict(by_id[rid])
            if d.get("question"):
                row["question"] = d["question"]
            if d.get("gold_answer"):
                row["gold_answer"] = d["gold_answer"]
            state[rid] = row
        elif action == "keep":
            state[rid] = by_id[rid]
    return [state.get(row["id"], row) for row in rows if state.get(row["id"], row) is not None]


def absence_flags(rows: list[dict], chunks: list[dict]) -> list[str]:
    """Trap validity: absence terms must miss the corpus and be unique across traps."""
    flags: list[str] = []
    corpus_text = " \n".join(c.get("text") or "" for c in chunks).lower()
    term_ids: dict[str, list[str]] = {}
    for row in rows:
        if row.get("slice") != "trap":
            continue
        rid = str(row.get("id"))
        term = str((row.get("absence_check") or {}).get("term") or "").strip().lower()
        if not term:
            continue
        term_ids.setdefault(term, []).append(rid)
        if term in corpus_text:
            flags.append(f"{rid}: absence_check term {term!r} appears in the corpus")
    for term, ids in term_ids.items():
        if len(ids) > 1:
            flags.append(f"{'/'.join(ids)}: duplicate absence term {term!r}")
    return flags
