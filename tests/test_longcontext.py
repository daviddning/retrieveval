"""Offline tests for the long-context arms (no API calls)."""

from __future__ import annotations

from retrieveval.generation import answerer
from retrieveval.generation import judge as judge_mod
from retrieveval.longcontext import (
    chunks_tokens,
    corpus_parts,
    fill_budget,
    gold_included,
    oracle_pile,
)


def _chunks(n: int = 500, size: int = 400) -> list[dict]:
    return [{"id": f"c{i:03d}", "text": "x" * size} for i in range(n)]


def test_fill_budget_deterministic_and_bounded() -> None:
    cs = _chunks()
    a = fill_budget(cs, 10_000, "s1")
    b = fill_budget(cs, 10_000, "s1")
    c = fill_budget(cs, 10_000, "s2")
    assert [x["id"] for x in a] == [x["id"] for x in b]
    assert [x["id"] for x in a] != [x["id"] for x in c]
    assert chunks_tokens(a) >= 10_000
    assert chunks_tokens(a) < 10_000 + 101  # stops within one chunk (100 tokens each)


def test_oracle_pile_places_gold_at_depth() -> None:
    cs = _chunks()
    by_id = {c["id"]: c for c in cs}
    q = {"relevant_chunk_ids": ["c001", "c250"], "answerable": True}
    for position, expected in (("start", 0.0), ("middle", 0.5), ("end", 1.0)):
        pile, depth = oracle_pile(cs, by_id, q, 10_000, position, "s")
        ids = [c["id"] for c in pile]
        assert "c001" in ids and "c250" in ids
        assert abs(depth - expected) < 0.05
        assert chunks_tokens(pile) >= 9_000  # filler budget minus the gold's ~800 tokens


def test_corpus_partitions_cover_all_in_order() -> None:
    cs = _chunks()
    parts = corpus_parts(cs, 10_000)
    flat = [c["id"] for p in parts for c in p]
    assert flat == [c["id"] for c in cs]
    assert all(chunks_tokens(p) >= 10_000 for p in parts[:-1])


def test_gold_included() -> None:
    q = {"relevant_chunk_ids": ["a", "b"]}
    assert gold_included(q, {"a", "b"})["gold_present"] is True
    assert gold_included(q, {"a"})["gold_present"] is False
    assert gold_included(q, {"a"})["frac_present"] == 0.5
    trap = {"relevant_chunk_ids": []}
    assert gold_included(trap, set())["gold_present"] is None


def test_judge_uses_judge_ids_when_present() -> None:
    chunks_by_id = {
        "a": {"id": "a", "text": "passage a"},
        "b": {"id": "b", "text": "passage b"},
    }
    row = {"retrieved_ids": ["a", "b"], "judge_ids": ["a"], "answer": "x [a]"}
    q = {"slice": "answerable", "question": "q?", "gold_answer": "g"}
    msgs = judge_mod.build_judge_messages(row, q, chunks_by_id)
    user = msgs[1]["content"]
    assert "passage a" in user
    assert "passage b" not in user


def test_answerer_passages_before_question() -> None:
    msgs = answerer.build_messages("qq", [{"id": "a", "text": "tt"}])
    user = msgs[1]["content"]
    assert user.index("Passages:") < user.index("Question:")


def test_reduce_messages_shape() -> None:
    msgs = answerer.build_reduce_messages("q?", ["NOT_IN_CORPUS", "ans [a]"])
    user = msgs[1]["content"]
    assert "Candidate 1" in user and "Candidate 2" in user
