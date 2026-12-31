"""Chunk the pinned issue threads into the same schema as the docs corpus.

Sections: title + body, then each kept comment. A section longer than
MAX_WORDS is truncated to its first MAX_WORDS (issue logs carry the error in
the head), then consecutive sections pack into <= MAX_WORDS chunks with the
thread title as breadcrumb, ids "issues/<n>#<i>" — byte-compatible with the
docs chunks so every retriever, answerer and judge works unchanged.

Verifies the raw threads against the pinned manifest before chunking, the
same way chunk.py verifies the docs snapshot hash.

    uv run python -m retrieveval.ingest.issues_chunk
"""

from __future__ import annotations

import hashlib
import json
import sys

from ..corpus import corpus_paths, load_chunks
from ..longcontext import chunks_tokens
from .chunk import MAX_WORDS, clean_prose
from .issues_fetch import ISSUES_DIR, MANIFEST_PATH, issue_digest


def thread_sections(issue: dict) -> list[tuple[str, str]]:
    """(heading, cleaned text) pairs: the body, then every kept comment."""
    sections: list[tuple[str, str]] = []
    body = clean_prose(issue.get("body") or "")
    if body:
        sections.append(("body", body))
    for comment in issue.get("comments") or []:
        text = clean_prose(comment.get("body") or "")
        if text:
            sections.append((f"comment by {comment.get('author')}", text))
    return sections


def chunk_thread(issue: dict, max_words: int = MAX_WORDS) -> list[dict]:
    """One thread -> packed chunks in the docs Chunk schema."""
    title = issue["title"]
    url = f"https://github.com/kubernetes/kubernetes/issues/{issue['number']}"
    chunks: list[dict] = []
    blocks: list[str] = []
    headings: list[str] = []
    cur_words = 0

    def emit() -> None:
        nonlocal blocks, headings, cur_words
        if not blocks:
            return
        text = "\n\n".join(blocks)
        chunks.append(
            {
                "id": f"issues/{issue['number']}#{len(chunks)}",
                "doc": f"issues/{issue['number']}",
                "title": title,
                "heading": headings[0],
                "url": url,
                "words": len(text.split()),
                "text": text,
            }
        )
        blocks, headings, cur_words = [], [], 0

    for heading, section_text in thread_sections(issue):
        words = section_text.split()
        if len(words) > max_words:
            section_text = " ".join(words[:max_words])
        block = f"{title} > {heading}\n\n{section_text}"
        block_words = len(block.split())
        if blocks and cur_words + block_words > max_words:
            emit()
        blocks.append(block)
        headings.append(heading)
        cur_words += block_words
    emit()
    return chunks


def content_sha(issues: list[dict]) -> str:
    """Aggregate content hash over the pinned threads, number-sorted."""
    ordered = sorted(issues, key=lambda i: i["number"])
    joined = "\n".join(issue_digest(i) for i in ordered)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def main() -> int:
    if not MANIFEST_PATH.exists():
        print(
            "no pinned manifest; run: uv run python -m retrieveval.ingest.issues_fetch",
            file=sys.stderr,
        )
        return 1
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    files = sorted(
        (p for p in ISSUES_DIR.glob("*.json") if p.stem.isdigit()), key=lambda p: int(p.stem)
    )
    issues = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    sha = content_sha(issues)
    if sha != manifest["content_sha256"]:
        print(
            f"ERROR: raw issues do not match the pinned manifest\n"
            f"  got      {sha}\n  expected {manifest['content_sha256']}",
            file=sys.stderr,
        )
        return 1

    chunks = [c for issue in issues for c in chunk_thread(issue)]
    chunks_path = corpus_paths("issues")["chunks"]
    chunks_path.write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks),
        encoding="utf-8",
        newline="\n",
    )

    words = sorted(c["words"] for c in chunks)
    n = len(words)
    print(f"threads: {len(issues)}   chunks: {n}")
    if n:
        print(
            f"chunk words: min={words[0]} p50={words[n // 2]} p90={words[int(n * 0.9)]} max={words[-1]}"
        )
        tok = chunks_tokens(chunks)
        docs_path = corpus_paths("docs")["chunks"]
        docs_tok = chunks_tokens(load_chunks(docs_path)) if docs_path.exists() else None
        note = f"~{docs_tok / 1e6:.2f}M" if docs_tok else "n/a"
        print(f"total ~{tok / 1e6:.2f}M tokens (chars/4 estimator; docs corpus {note})")
    print(f"wrote {chunks_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
