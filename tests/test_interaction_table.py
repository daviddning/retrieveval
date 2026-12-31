"""Tests for the corpus x system interaction table."""

from retrieveval.interaction import build_interaction, render_markdown

BENCH = {
    "docs": {
        "dense": {"answerable": {"recall@5": 0.756}},
        "bm25": {"answerable": {"recall@5": 0.867}},
        "hybrid": {"answerable": {"recall@5": 0.878}},
        "rerank": {"answerable": {"recall@5": 0.856}},
    },
    "issues": {
        "dense": {"answerable": {"recall@5": 0.5}},
        "bm25": {"answerable": {"recall@5": 0.7}},
        "hybrid": {"answerable": {"recall@5": 0.8}},
        "rerank": {"answerable": {"recall@5": 0.75}},
    },
}
GEN = {
    "docs": {
        "dense": {"correct_rate": 0.825, "false_confidence_rate": 0.067},
        "bm25": {"correct_rate": 0.908, "false_confidence_rate": 0.0},
        "hybrid": {"correct_rate": 0.95, "false_confidence_rate": 0.067},
        "rerank": {"correct_rate": 0.892, "false_confidence_rate": 0.033},
    },
    "issues": {
        "dense": {"correct_rate": 0.6, "false_confidence_rate": 0.1},
        "bm25": {"correct_rate": 0.8, "false_confidence_rate": 0.0},
        "hybrid": {"correct_rate": 0.85, "false_confidence_rate": 0.0},
        "rerank": {"correct_rate": 0.83, "false_confidence_rate": 0.0},
        "scan-1m": {"correct_rate": 0.9, "false_confidence_rate": 0.0},
    },
}
SCAN = {
    "docs": {"correct_rate": 0.925, "tokens_per_correct": 279538.9},
    "issues": {"correct_rate": 0.9, "tokens_per_correct": 210000.0},
}


def test_cells_combine_benchmark_and_generation():
    table = build_interaction(BENCH, GEN, SCAN)
    docs_hybrid = table["docs"]["hybrid"]
    assert docs_hybrid["recall@5"] == 0.878
    assert docs_hybrid["correct_rate"] == 0.95
    assert docs_hybrid["false_confidence_rate"] == 0.067
    issues_dense = table["issues"]["dense"]
    assert issues_dense["recall@5"] == 0.5
    assert issues_dense["correct_rate"] == 0.6


def test_scan_row_uses_scan_source():
    table = build_interaction(BENCH, GEN, SCAN)
    assert table["docs"]["scan-1m"]["correct_rate"] == 0.925
    assert table["issues"]["scan-1m"]["tokens_per_correct"] == 210000.0
    assert "recall@5" not in table["docs"]["scan-1m"]


def test_missing_system_stays_absent():
    table = build_interaction(BENCH, GEN, SCAN)
    # docs has no scan-1m generation entry, so its scan row comes from SCAN only
    assert "correct_rate" in table["docs"]["scan-1m"]
    # a system present in one corpus but not the other is simply absent
    table2 = build_interaction(BENCH, {"docs": GEN["docs"], "issues": {}}, SCAN)
    assert "dense" not in table2["issues"] or "correct_rate" not in table2["issues"]["dense"]


def test_markdown_renders_both_corpora_and_all_systems():
    table = build_interaction(BENCH, GEN, SCAN)
    md = render_markdown(table)
    assert "docs" in md and "issues" in md
    for system in ("dense", "bm25", "hybrid", "rerank", "scan-1m"):
        assert system in md
    assert "0.95" in md  # docs hybrid correct rate
