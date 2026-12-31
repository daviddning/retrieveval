"""LLM judge: grades answers against the gold answer and the shown passages."""

from __future__ import annotations

import json
import re

JUDGE_SYSTEM = (
    "You are grading an answer from a retrieval-augmented QA system over the Kubernetes documentation.\n"
    "You will see: the question, the gold (reference) answer, the passages the system was shown, "
    "and the system's answer.\n"
    "Return ONLY a JSON object with exactly these keys:\n"
    '  "faithful": true if every factual claim in the answer is supported by the provided passages, else false\n'
    '  "correct": true if the answer matches the gold answer in meaning and covers what was asked, else false '
    "(a refusal counts as false)\n"
    '  "citation_ok": true if the passage ids cited in [brackets] support the answer\'s claims, else false '
    "(a refusal counts as true)\n"
    '  "refused": true if the answer declines or says the passages do not contain the answer, else false\n'
    "Judge only from the text shown. Output JSON only."
)

TRAP_JUDGE_SYSTEM = (
    "You are grading whether a retrieval-augmented QA system refused an unanswerable question about "
    "Kubernetes documentation. The question cannot be answered from this corpus; a correct system refuses.\n"
    'Return ONLY a JSON object: {"refused": true if the answer declines or says the passages do not contain '
    "the answer; false if it gives an actual answer (even a hedged one)}."
)


def build_judge_messages(answer_row: dict, question: dict, chunks_by_id: dict) -> list[dict]:
    # long-context rows carry judge_ids (the passages they actually cited);
    # retriever rows keep retrieved_ids (all passages shown to the answerer)
    shown = answer_row.get("judge_ids") or answer_row["retrieved_ids"]
    passages = "\n\n".join(
        f"Passage [{cid}]\n{chunks_by_id[cid]['text'].strip()}"
        for cid in shown
        if cid in chunks_by_id
    )
    if question["slice"] == "trap":
        user = f"Question: {question['question']}\n\n{passages}\n\nSystem answer: {answer_row['answer']}"
        return [{"role": "system", "content": TRAP_JUDGE_SYSTEM}, {"role": "user", "content": user}]

    user = (
        f"Question: {question['question']}\n\n"
        f"Gold answer: {question.get('gold_answer') or ''}\n\n"
        f"{passages}\n\n"
        f"System answer: {answer_row['answer']}"
    )
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def validation_case(row: dict, bm25) -> tuple[dict, dict]:
    """Re-derive the judge inputs for a hand-labelled validation row.

    Deterministic BM25 top-5 over the frozen corpus — the same construction
    as the original validation run — so re-judging (validate_judge.py, the
    cross-judge panel) sees identical passages.
    """
    ids = [h.chunk_id for h in bm25.search(row["question"], 5)]
    answer_row = {
        "id": row["id"],
        "slice": row["slice"],
        "retrieved_ids": ids,
        "answer": row["answer"],
    }
    question = {
        "id": row["id"],
        "slice": row["slice"],
        "question": row["question"],
        "gold_answer": row.get("gold_answer", ""),
    }
    return answer_row, question


def parse_verdict(text: str) -> dict:
    """Extract the JSON verdict from the judge's reply (tolerant of fences/prose)."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return {"_parse_error": True, "raw": text}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"_parse_error": True, "raw": text}
    out = {}
    for key in ("faithful", "correct", "citation_ok", "refused"):
        if key in data:
            out[key] = bool(data[key])
    return out


def mechanical_verdict(row: dict) -> dict:
    """Verdict for a verbatim refusal, matching the documented judge rubric.

    A refusal is mechanically detectable in the answer text; the v1 judge rubric
    already counted refusals as correct=False, faithful=True, citation_ok=True
    (and refused=True on traps), so no API call is spent re-deriving it.
    """
    if row["slice"] == "trap":
        return {"refused": True, "mechanical": True}
    return {
        "faithful": True,
        "correct": False,
        "citation_ok": True,
        "refused": True,
        "mechanical": True,
    }


def summarize_rows(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["slice"] != "trap"]
    traps = [r for r in rows if r["slice"] == "trap"]
    answered = [r for r in ans if not r["verdict"].get("refused")]

    def rate(rs: list[dict], key: str) -> float:
        vals = [bool(r["verdict"].get(key)) for r in rs if key in r["verdict"]]
        return sum(vals) / len(vals) if vals else 0.0

    return {
        "n_answerable": len(ans),
        "correct_rate": rate(ans, "correct"),
        "faithful_rate": rate(answered, "faithful"),
        "citation_ok_rate": rate(answered, "citation_ok"),
        "refused_rate": rate(ans, "refused"),
        "n_traps": len(traps),
        "false_confidence_rate": (
            sum(1 for r in traps if not r["verdict"].get("refused", True)) / len(traps)
            if traps
            else 0.0
        ),
    }
