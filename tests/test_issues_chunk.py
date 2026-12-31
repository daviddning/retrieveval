"""Chunker tests for the k8s issues corpus: sections, packing, pin checks."""

import hashlib

from retrieveval.ingest.issues_chunk import chunk_thread, content_sha, thread_sections
from retrieveval.ingest.issues_fetch import issue_digest


def _issue(number=101, title="Pod stuck in CrashLoopBackOff", body=None, comments=None):
    return {
        "number": number,
        "title": title,
        "body": body if body is not None else ("restart back-off " * 40).strip(),
        "author": "alice",
        "closed_at": "2026-01-02T00:00:00Z",
        "comments": comments
        if comments is not None
        else [{"author": "bob", "body": "fixed by the rollback"}],
    }


def test_sections_are_body_then_comments():
    sections = thread_sections(_issue())
    assert [h for h, _ in sections] == ["body", "comment by bob"]


def test_empty_sections_are_skipped():
    issue = _issue(comments=[{"author": "bob", "body": "   "}])
    assert [h for h, _ in thread_sections(issue)] == ["body"]


def test_chunk_schema_matches_docs_chunks():
    first = chunk_thread(_issue())[0]
    assert set(first) == {"id", "doc", "title", "heading", "url", "words", "text"}
    assert first["id"] == "issues/101#0"
    assert first["doc"] == "issues/101"
    assert first["url"] == "https://github.com/kubernetes/kubernetes/issues/101"
    assert first["title"] == "Pod stuck in CrashLoopBackOff"
    assert first["heading"] == "body"
    # breadcrumb embedded as the first line, like the docs chunks
    assert first["text"].startswith("Pod stuck in CrashLoopBackOff > body")


def test_small_sections_pack_into_one_chunk():
    assert len(chunk_thread(_issue())) == 1


def test_long_section_is_truncated_not_windowed():
    # 800-word log spam: the head carries the error, so truncate to the first window
    issue = _issue(body=("alpha beta " * 400).strip() + " TAILMARKER")
    chunks = chunk_thread(issue)
    body_chunks = [c for c in chunks if c["heading"] == "body"]
    assert len(body_chunks) == 1
    assert body_chunks[0]["words"] <= 612  # 600-word cap + breadcrumb line
    # the tail of the log is gone
    assert "TAILMARKER" not in body_chunks[0]["text"]


def test_long_thread_splits_and_ids_increment():
    issue = _issue(
        body=("word " * 590).strip(),
        comments=[{"author": "u1", "body": "one"}, {"author": "u2", "body": "two"}],
    )
    chunks = chunk_thread(issue)
    assert len(chunks) >= 2
    assert [c["id"] for c in chunks] == [f"issues/101#{i}" for i in range(len(chunks))]


def test_content_sha_matches_fetch_recipe():
    issues = [_issue(number=2), _issue(number=1)]
    expected = hashlib.sha256(
        "\n".join(issue_digest(i) for i in sorted(issues, key=lambda x: x["number"])).encode()
    ).hexdigest()
    assert content_sha(issues) == expected
    tampered = [_issue(number=2, body="different"), _issue(number=1)]
    assert content_sha(tampered) != expected
