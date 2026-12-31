"""Registry tests: corpus name -> resolved paths for every pipeline stage."""

import pytest

from retrieveval.corpus import corpus_paths
from retrieveval.paths import CHUNKS_PATH, INDEX_DIR, REPO_ROOT


def test_docs_registry_matches_defaults():
    paths = corpus_paths("docs")
    assert paths["chunks"] == CHUNKS_PATH
    assert paths["questions"] == REPO_ROOT / "eval" / "questions.jsonl"
    assert paths["dense_index"] == INDEX_DIR / "dense-bge-small-en-v1.5.faiss"


def test_issues_registry_resolves():
    paths = corpus_paths("issues")
    assert paths["chunks"].name == "issues_chunks.jsonl"
    assert paths["questions"].name == "questions_issues.jsonl"
    assert paths["dense_index"].name.startswith("issues-")
    assert paths["dense_index"].parent == INDEX_DIR


def test_default_corpus_is_docs():
    assert corpus_paths() == corpus_paths("docs")


def test_unknown_corpus_raises():
    with pytest.raises(ValueError, match="unknown corpus"):
        corpus_paths("bogus")
