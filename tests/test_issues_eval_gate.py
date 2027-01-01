"""Gate: the frozen issues eval set matches its pinned sha256 and composition.

No corpus dependency: runs in CI where data/ is absent.
"""

import hashlib
import json

from retrieveval.paths import REPO_ROOT

QUESTIONS = REPO_ROOT / "eval" / "questions_issues.jsonl"
FROZEN_SHA = "ae1c9e9fc473e3ecb2b50f5cee1d192ac4f04e6c2016e439eb1cb60432b38c5b"


def test_frozen_sha():
    assert hashlib.sha256(QUESTIONS.read_bytes()).hexdigest() == FROZEN_SHA


def test_composition():
    text = QUESTIONS.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert len(rows) == 150
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["slice"]] = counts.get(row["slice"], 0) + 1
    assert counts == {"answerable": 90, "multi_hop": 30, "trap": 30}
    assert [r["id"] for r in rows] == [f"q{i:03d}" for i in range(1, 151)]
    for row in rows:
        if row["slice"] == "trap":
            assert row["absence_check"]["term"]
