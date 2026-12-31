"""Guard: results/stats_v1.json must recompute from the tracked export.

Deliberately re-derives the paired vectors from per_question_v1.jsonl
instead of calling run_stats.py, so a join bug there cannot pass this gate.
"""

import hashlib
import json
import math

from retrieveval.paths import REPO_ROOT
from retrieveval.stats import mcnemar_exact, paired_bootstrap_delta

EXPORT = REPO_ROOT / "results" / "per_question_v1.jsonl"
STATS = REPO_ROOT / "results" / "stats_v1.json"
SCORED = ("answerable", "multi_hop")


def _rows() -> list[dict]:
    text = EXPORT.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_export_hash_in_stats_file_matches_disk():
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    digest = hashlib.sha256(EXPORT.read_bytes()).hexdigest()
    assert stats["export_sha256"] == digest


def test_published_hypotheses_recompute_from_export():
    rows = _rows()
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    cases = (("H1", "hybrid-5", "scan-1m"), ("H2", "hybrid-k200", "random-128k"))
    for name, arm_a, arm_b in cases:
        published = stats["hypotheses"][name]
        by_arm = {
            arm: {r["id"]: r for r in rows if r["arm"] == arm and r["slice"] in SCORED}
            for arm in (arm_a, arm_b)
        }
        shared = sorted(set(by_arm[arm_a]) & set(by_arm[arm_b]))
        a_yes = [by_arm[arm_a][q]["correct"] is True for q in shared]
        b_yes = [by_arm[arm_b][q]["correct"] is True for q in shared]
        boot = paired_bootstrap_delta(a_yes, b_yes)
        assert published["n_shared"] == len(shared)
        assert math.isclose(published["boot"]["delta"], boot["delta"])
        assert math.isclose(published["boot"]["ci_low"], boot["ci_low"])
        assert math.isclose(published["boot"]["ci_high"], boot["ci_high"])
        p_expected = mcnemar_exact(
            sum(a and not b for a, b in zip(a_yes, b_yes)),
            sum(b and not a for a, b in zip(a_yes, b_yes)),
        )
        assert math.isclose(published["p_exact"], p_expected)


def test_export_matches_published_headline_counts():
    # Frozen headline scores from the README / project-log Day 1-2 tables.
    rows = _rows()

    def correct(arm: str) -> int:
        return sum(1 for r in rows if r["arm"] == arm and r["correct"] is True)

    assert correct("hybrid-5") == 113
    assert correct("scan-1m") == 111
    assert correct("oracle-1m") == 74
    assert correct("hybrid-k50") == 50
    assert correct("hybrid-k200") == 49
    assert correct("random-128k") == 3
    assert correct("random-1m") == 25
