"""Grounded answerer: strict prompt, citations, explicit refusal marker.

Also hosts the batched answering used by the scan arm, the scan aggregation
rules (scan_finalize), and the reduce step.
"""

from __future__ import annotations

import re

from ..llm import chat

NOT_IN_CORPUS = "NOT_IN_CORPUS"

SYSTEM_PROMPT = (
    "You answer questions about Kubernetes using ONLY the provided documentation passages.\n"
    "Rules:\n"
    "- Use only facts stated in the passages.\n"
    "- Cite the passage id in square brackets after each claim, e.g. [concepts/workloads/pods/init-containers#2].\n"
    "- If the passages do not contain the answer, reply exactly: NOT_IN_CORPUS\n"
    "- Keep the answer short: 1-3 sentences."
)

BATCH_SYSTEM = (
    "You answer questions about Kubernetes using ONLY the provided documentation passages.\n"
    "Rules:\n"
    "- Answer EVERY question. Start each answer on its own line with the question's\n"
    "  number, exactly like 'Q1:', so answers can be split apart.\n"
    "- Use only facts stated in the passages.\n"
    "- Cite the passage id in square brackets after each claim.\n"
    "- If the passages do not contain the answer to a question, answer that\n"
    "  question with exactly NOT_IN_CORPUS\n"
    "- Keep each answer 1-3 sentences."
)

REDUCE_SYSTEM = (
    "You merge candidate answers about Kubernetes, each produced from a different "
    "section of the documentation.\n"
    "Rules:\n"
    "- Use only facts stated in the candidates.\n"
    "- Keep the passage ids cited in square brackets after each claim, as in the candidates.\n"
    "- If every candidate is exactly NOT_IN_CORPUS, reply exactly: NOT_IN_CORPUS\n"
    "- Otherwise produce ONE final answer: 1-3 sentences, preferring the most complete "
    "and specific candidate; merge distinct facts when they do not conflict.\n"
)

_CITATION_RE = re.compile(r"\[([^[\]\s]+)\]")
_QNUM_RE = re.compile(r"(?:^|\n)\s*Q(\d{1,3})\s*[:.]?\s*")


def format_passages(chunks: list[dict]) -> str:
    return "\n\n".join(f"Passage [{c['id']}]\n{c['text'].strip()}" for c in chunks)


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    # passages before the question: a shared pile becomes a cacheable prefix
    user = (
        f"Passages:\n{format_passages(chunks)}\n\n"
        f"Question: {question}\n\n"
        "Answer the question using only these passages."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def build_batch_messages(questions: list[tuple[str, str]], chunks: list[dict]) -> list[dict]:
    """questions: (qid, question text) pairs; answers come back numbered Q1..Qn."""
    qs = "\n".join(f"Q{i + 1}: {text}" for i, (_qid, text) in enumerate(questions))
    user = (
        f"Passages:\n{format_passages(chunks)}\n\n"
        f"Questions:\n{qs}\n\n"
        "Answer every question using only these passages."
    )
    return [{"role": "system", "content": BATCH_SYSTEM}, {"role": "user", "content": user}]


def build_reduce_messages(question: str, candidates: list[str]) -> list[dict]:
    joined = "\n\n".join(f"Candidate {i + 1}:\n{c.strip()}" for i, c in enumerate(candidates))
    user = f"Question: {question}\n\n{joined}\n\nProduce the final answer."
    return [{"role": "system", "content": REDUCE_SYSTEM}, {"role": "user", "content": user}]


def parse_citations(answer: str, valid_ids: set[str]) -> list[str]:
    out: list[str] = []
    for match in _CITATION_RE.finditer(answer):
        cid = match.group(1)
        if cid in valid_ids and cid not in out:
            out.append(cid)
    return out


def parse_batch_answers(content: str, n: int) -> list[str] | None:
    """Split a batched reply into exactly n answers, or None if it does not parse."""
    matches = list(_QNUM_RE.finditer(content or ""))
    if len(matches) != n:
        return None
    out: list[str] = []
    for i, m in enumerate(matches):
        if int(m.group(1)) != i + 1:
            return None
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        out.append(content[m.end() : end].strip())
    return out


def answer_question(question: str, chunks: list[dict], chat_fn=chat) -> dict:
    """Return {"answer", "cited_ids", "refused", "usage"} for one question + its passages."""
    usage: dict = {}
    content = (chat_fn(build_messages(question, chunks), usage_out=usage) or "").strip()
    return {
        "answer": content,
        "cited_ids": parse_citations(content, {c["id"] for c in chunks}),
        "refused": NOT_IN_CORPUS in content.upper(),
        "usage": usage,
    }


def answer_batch(
    questions: list[tuple[str, str]], chunks: list[dict], chat_fn=chat
) -> tuple[dict[str, dict], dict] | None:
    """Answer a batch of questions against one shared pile.

    Returns ({qid: {answer, cited_ids, refused}}, usage) or None when the reply
    does not split cleanly (caller falls back to per-question calls).
    """
    usage: dict = {}
    content = (
        chat_fn(build_batch_messages(questions, chunks), usage_out=usage, max_tokens=8000) or ""
    ).strip()
    answers = parse_batch_answers(content, len(questions))
    if answers is None:
        return None
    valid = {c["id"] for c in chunks}
    out: dict[str, dict] = {}
    for (qid, _text), ans in zip(questions, answers):
        out[qid] = {
            "answer": ans,
            "cited_ids": parse_citations(ans, valid),
            "refused": NOT_IN_CORPUS in ans.upper(),
        }
    return out, usage


def reduce_answers(question: str, candidates: list[str], valid_ids: set[str], chat_fn=chat) -> dict:
    """Merge per-part candidates into one final answer (scan arm reduce step)."""
    usage: dict = {}
    content = (chat_fn(build_reduce_messages(question, candidates), usage_out=usage) or "").strip()
    return {
        "answer": content,
        "cited_ids": parse_citations(content, valid_ids),
        "refused": NOT_IN_CORPUS in content.upper(),
        "usage": usage,
    }


def scan_finalize(
    question: str,
    part_results: list[dict],
    valid_ids: set[str],
    chat_fn=chat,
) -> dict:
    """Pre-registered scan aggregation rules.

    - every part refused  -> final answer NOT_IN_CORPUS (no LLM call)
    - exactly one answer -> that answer is final (no LLM call)
    - two or more answers-> one reduce call merges them
    """
    answered = [r for r in part_results if not r["refused"]]
    if not answered:
        return {
            "answer": NOT_IN_CORPUS,
            "cited_ids": [],
            "refused": True,
            "reduce_used": False,
            "usage": {},
        }
    if len(answered) == 1:
        ans = answered[0]["answer"]
        return {
            "answer": ans,
            "cited_ids": parse_citations(ans, valid_ids),
            "refused": False,
            "reduce_used": False,
            "usage": {},
        }
    red = reduce_answers(question, [r["answer"] for r in answered], valid_ids, chat_fn=chat_fn)
    return {**red, "reduce_used": True}
