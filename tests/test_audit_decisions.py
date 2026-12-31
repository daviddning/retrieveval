"""Tests for applying audit decisions to draft question rows."""

from retrieveval.questions import apply_decisions


def _rows():
    return [
        {"id": "q001", "question": "original one", "gold_answer": "gold one"},
        {"id": "q002", "question": "original two", "gold_answer": "gold two"},
        {"id": "q003", "question": "original three", "gold_answer": "gold three"},
    ]


def test_keep_fix_skip():
    decisions = [
        {"id": "q001", "action": "keep"},
        {"id": "q002", "action": "fix", "question": "fixed two", "gold_answer": "fixed gold"},
        {"id": "q003", "action": "skip"},
    ]
    out = apply_decisions(_rows(), decisions)
    assert [r["id"] for r in out] == ["q001", "q002"]
    assert out[0]["question"] == "original one"
    assert out[1]["question"] == "fixed two"
    assert out[1]["gold_answer"] == "fixed gold"


def test_fix_updates_only_given_fields():
    decisions = [{"id": "q002", "action": "fix", "question": "fixed two"}]
    out = apply_decisions(_rows(), decisions)
    fixed = next(r for r in out if r["id"] == "q002")
    assert fixed["question"] == "fixed two"
    assert fixed["gold_answer"] == "gold two"


def test_last_decision_wins():
    decisions = [
        {"id": "q001", "action": "skip"},
        {"id": "q001", "action": "keep"},
    ]
    out = apply_decisions(_rows(), decisions)
    assert [r["id"] for r in out] == ["q001", "q002", "q003"]


def test_unknown_ids_are_ignored():
    decisions = [{"id": "q999", "action": "skip"}]
    assert len(apply_decisions(_rows(), decisions)) == 3


def test_unaudited_rows_are_kept_by_the_mapping():
    out = apply_decisions(_rows(), [{"id": "q002", "action": "skip"}])
    assert [r["id"] for r in out] == ["q001", "q003"]


def test_does_not_mutate_input_rows():
    rows = _rows()
    apply_decisions(rows, [{"id": "q002", "action": "fix", "question": "changed"}])
    assert rows[1]["question"] == "original two"
