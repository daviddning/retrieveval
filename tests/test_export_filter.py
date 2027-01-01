"""Tests for the corpus-aware judged-file filter (export byte-stability)."""

from retrieveval.analysis import judged_files


def test_docs_excludes_issues_arms(tmp_path):
    for name in ("judged_bm25.jsonl", "judged_scan-1m.jsonl", "judged_issues-dense.jsonl"):
        (tmp_path / name).write_text("")
    names = [p.name for p in judged_files(tmp_path, "docs")]
    assert names == ["judged_bm25.jsonl", "judged_scan-1m.jsonl"]


def test_issues_selects_only_issues_arms(tmp_path):
    for name in ("judged_bm25.jsonl", "judged_issues-hybrid.jsonl", "judged_issues-scan-1m.jsonl"):
        (tmp_path / name).write_text("")
    names = [p.name for p in judged_files(tmp_path, "issues")]
    assert names == ["judged_issues-hybrid.jsonl", "judged_issues-scan-1m.jsonl"]
