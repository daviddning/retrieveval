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


def _fake_chat_factory(reply: str, calls: list):
    def fake(messages, *, usage_out=None, **kwargs):
        calls.append(messages)
        return reply

    return fake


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


def test_mechanical_verdict() -> None:
    trap = judge_mod.mechanical_verdict({"slice": "trap"})
    assert trap == {"refused": True, "mechanical": True}
    ans = judge_mod.mechanical_verdict({"slice": "answerable"})
    assert ans["correct"] is False and ans["refused"] is True and ans["mechanical"] is True


def test_parse_batch_answers() -> None:
    good = "Q1: alpha [a]\nQ2: NOT_IN_CORPUS\nQ3: wraps\nover two lines [c]"
    out = answerer.parse_batch_answers(good, 3)
    assert out is not None
    assert out[0] == "alpha [a]"
    assert out[1] == "NOT_IN_CORPUS"
    assert "over two lines [c]" in out[2]
    assert answerer.parse_batch_answers("Q1: only one", 2) is None
    assert answerer.parse_batch_answers("Q2: wrong start", 1) is None
    assert answerer.parse_batch_answers("Q1: a\nQ3: c", 2) is None


def test_answer_batch_splits_and_flags_refusals() -> None:
    calls: list = []
    fake = _fake_chat_factory("Q1: yes [a]\nQ2: NOT_IN_CORPUS", calls)
    chunks = [{"id": "a", "text": "t"}]
    out, usage = answerer.answer_batch([("q1", "first?"), ("q2", "second?")], chunks, chat_fn=fake)
    assert out["q1"]["refused"] is False and out["q1"]["cited_ids"] == ["a"]
    assert out["q2"]["refused"] is True
    assert usage == {}


def test_scan_finalize_rules() -> None:
    calls: list = []
    fake = _fake_chat_factory("merged [b]", calls)
    valid = {"a", "b"}

    all_refused = [
        {"part": 0, "refused": True, "answer": "NOT_IN_CORPUS"},
        {"part": 1, "refused": True, "answer": "NOT_IN_CORPUS"},
    ]
    out = answerer.scan_finalize("q?", all_refused, valid, chat_fn=fake)
    assert out["refused"] is True and out["reduce_used"] is False and calls == []

    one = [
        {"part": 0, "refused": True, "answer": "NOT_IN_CORPUS"},
        {"part": 1, "refused": False, "answer": "ans [a]"},
    ]
    out = answerer.scan_finalize("q?", one, valid, chat_fn=fake)
    assert out["answer"] == "ans [a]" and out["reduce_used"] is False and calls == []

    two = [
        {"part": 0, "refused": False, "answer": "a1 [a]"},
        {"part": 1, "refused": False, "answer": "a2 [b]"},
    ]
    out = answerer.scan_finalize("q?", two, valid, chat_fn=fake)
    assert out["answer"] == "merged [b]" and out["reduce_used"] is True and len(calls) == 1
