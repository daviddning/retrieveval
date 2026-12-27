"""Long-context passage arms for the cost-accuracy frontier study.

Passage providers that replace (or transcend) retrieval:

- random@B  : one seeded draw of chunks filling a ~B-token budget, shared by
  every question -- the realistic "paste a big slice once, ask many
  questions" strategy. Gold presence is luck (~ budget/corpus); recorded per
  question. Contestant.
- oracle@B  : the question's gold chunks placed at a chosen depth inside a
  ~B-token pile. Presence guaranteed by construction; measures pure
  extraction. A CONTROL, never a contestant -- it uses the answer key.
- scan      : the corpus split into ordered parts that fit the window; every
  question is answered per part (map), then one reduce step merges the
  per-part answers. The honest whole-corpus strategy (corpus > window).

Token budgets use a chars-per-token estimate (calibrated against the API's
usage.prompt_tokens; see project-log). Seeds are recorded in every results
row so any pile can be reconstructed exactly.
"""

from __future__ import annotations

import random

# Deliberately CONSERVATIVE. True corpus-wide ratio measured 2026-12-27:
# a 1M-budget pile at 4.467 (from a prose-biased 600-chunk sample) came to
# 1,074,607 real prompt tokens -> the random-mix ratio is ~4.16-4.21
# chars/token. Keeping 4.0 sizes 1M-budget piles at ~950K real tokens, so
# pile + passage formatting + completion fit the 1,048,576 window with
# ~80K headroom. Analysis always uses the API's actual usage tokens anyway;
# this constant only decides how many chunks go into a pile.
CHARS_PER_TOKEN = 4.0


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN)


def chunks_tokens(chunks: list[dict]) -> int:
    return sum(estimate_tokens(c["text"]) for c in chunks)


def fill_budget(chunks: list[dict], budget_tokens: int, seed: str) -> list[dict]:
    """Seeded uniform shuffle of chunks, taken until the budget is filled."""
    rng = random.Random(seed)
    pool = list(chunks)
    rng.shuffle(pool)
    out: list[dict] = []
    total = 0
    for c in pool:
        if total >= budget_tokens:
            break
        out.append(c)
        total += estimate_tokens(c["text"])
    return out


def random_pile(chunks: list[dict], budget_tokens: int, seed: str) -> list[dict]:
    """The shared 'pasted slice': one seeded draw, same for every question."""
    return fill_budget(chunks, budget_tokens, seed)


def oracle_pile(
    chunks: list[dict],
    by_id: dict[str, dict],
    question: dict,
    budget_tokens: int,
    position: str,
    seed: str,
) -> tuple[list[dict], float]:
    """Gold chunks placed at `position` (start/middle/end) inside a filler pile.

    The pile totals ~budget_tokens (filler + gold). Returns (pile, depth)
    where depth is the gold's fractional position in the pile (0.0..1.0).
    """
    gold_ids = [i for i in question.get("relevant_chunk_ids", []) if i in by_id]
    gold = [by_id[i] for i in gold_ids]
    filler_pool = [c for c in chunks if c["id"] not in set(gold_ids)]
    filler = fill_budget(filler_pool, max(0, budget_tokens - chunks_tokens(gold)), seed)
    n = len(filler)
    idx = {"start": 0, "middle": n // 2, "end": n}[position]
    pile = filler[:idx] + gold + filler[idx:]
    depth = (idx / n) if n else 0.0
    return pile, depth


def corpus_parts(chunks: list[dict], part_budget_tokens: int) -> list[list[dict]]:
    """Contiguous, corpus-ordered parts of ~part_budget_tokens each."""
    parts: list[list[dict]] = []
    cur: list[dict] = []
    total = 0
    for c in chunks:
        cur.append(c)
        total += estimate_tokens(c["text"])
        if total >= part_budget_tokens:
            parts.append(cur)
            cur, total = [], 0
    if cur:
        parts.append(cur)
    return parts


def gold_included(question: dict, pile_ids: set[str]) -> dict:
    """Diagnostic: which gold chunks made it into the pile."""
    gold_ids = question.get("relevant_chunk_ids") or []
    if not gold_ids:
        return {"gold_present": None, "frac_present": None}
    present = [i for i in gold_ids if i in pile_ids]
    return {
        "gold_present": len(present) == len(gold_ids),
        "frac_present": len(present) / len(gold_ids),
    }
