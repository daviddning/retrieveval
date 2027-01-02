"""Guard: results/agent_ablation_v1.json must recompute from the tracked export."""

import hashlib
import json
import math

from retrieveval.paths import REPO_ROOT
from retrieveval.stats import mcnemar_exact, paired_bootstrap_delta

EXPORT = REPO_ROOT / "results" / "per_question_ablation_v1.jsonl"
RESULTS = REPO_ROOT / "results" / "agent_ablation_v1.json"
FROZEN_EXPORT_SHA = "4e6afb9e614d346ccaa5a86a13a7da178207d693055ef7d38b5d9a24ed169f13"
SCORED = ("answerable", "multi_hop")


def _rows() -> list[dict]:
    text = EXPORT.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_export_sha_pinned():
    assert hashlib.sha256(EXPORT.read_bytes()).hexdigest() == FROZEN_EXPORT_SHA


def test_h7_recomputes_from_export():
    rows = _rows()
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    published = results["hypotheses"]["H7"]
    arm_a, arm_b = "ablation-mcp-tool", "ablation-no-tool"
    by_arm = {
        arm: {r["id"]: r for r in rows if r["arm"] == arm and r["slice"] in SCORED}
        for arm in (arm_a, arm_b)
    }
    shared = sorted(set(by_arm[arm_a]) & set(by_arm[arm_b]))
    a_yes = [by_arm[arm_a][q]["correct"] is True for q in shared]
    b_yes = [by_arm[arm_b][q]["correct"] is True for q in shared]
    boot = paired_bootstrap_delta(a_yes, b_yes)
    assert published["n_shared"] == len(shared) == 60
    assert math.isclose(published["boot"]["delta"], boot["delta"])
    assert math.isclose(published["boot"]["ci_low"], boot["ci_low"])
    assert math.isclose(published["boot"]["ci_high"], boot["ci_high"])
    p_expected = mcnemar_exact(
        sum(a and not b for a, b in zip(a_yes, b_yes)),
        sum(b and not a for a, b in zip(a_yes, b_yes)),
    )
    assert math.isclose(published["p_exact"], p_expected)


def test_headline_counts_and_smoke():
    rows = _rows()

    def correct(arm: str) -> int:
        return sum(1 for r in rows if r["arm"] == arm and r["correct"] is True)

    assert correct("ablation-mcp-tool") == 59
    assert correct("ablation-no-tool") == 32
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert results["arms"]["ablation-mcp-tool"]["hallucinated_citations"] == 0
    assert results["http_smoke"]["n"] == 10
    assert results["http_smoke"]["answered"] == 10
