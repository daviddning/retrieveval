"""Load the processed chunk corpus and resolve corpus-wide paths."""

from __future__ import annotations

import json
from pathlib import Path

from .paths import CHUNKS_PATH, INDEX_DIR, PROCESSED_DIR, REPO_ROOT
from .retrieval.dense import INDEX_PATH as DOCS_DENSE_INDEX

# corpus name -> shared paths used by every pipeline stage.
CORPORA = {
    "docs": {
        "chunks": CHUNKS_PATH,
        "questions": REPO_ROOT / "eval" / "questions.jsonl",
        "dense_index": DOCS_DENSE_INDEX,
    },
    "issues": {
        "chunks": PROCESSED_DIR / "issues_chunks.jsonl",
        "questions": REPO_ROOT / "eval" / "questions_issues.jsonl",
        "dense_index": INDEX_DIR / "issues-dense-bge-small-en-v1.5.faiss",
    },
}


def corpus_paths(name: str = "docs") -> dict:
    """Resolve the shared paths for a corpus ('docs' | 'issues')."""
    try:
        return dict(CORPORA[name])
    except KeyError:
        raise ValueError(f"unknown corpus {name!r}") from None


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
