"""Gate: the frozen multi-hop-60 eval file matches its sha and composition."""

import hashlib
import json

from retrieveval.paths import REPO_ROOT

QUESTIONS = REPO_ROOT / "eval" / "questions_multihop60.jsonl"
FROZEN_SHA = "b22c8b4b9f9ced9ee9431bc0529ef11173fe0e8ba65e350d9c731ef4d99978de"


def test_frozen_sha():
    assert hashlib.sha256(QUESTIONS.read_bytes()).hexdigest() == FROZEN_SHA


def test_composition_and_subclaims():
    text = QUESTIONS.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert len(rows) == 60
    assert [r["id"] for r in rows] == [f"q{i}" for i in range(121, 181)]
    for row in rows:
        assert row["slice"] == "multi_hop"
        assert row["answerable"] is True
        rel = row["relevant_chunk_ids"]
        assert len(rel) == 2
        subs = row["subclaims"]
        assert len(subs) == 2
        covered = {c for s in subs for c in s["gold_chunk_ids"]}
        assert set(rel) <= covered
