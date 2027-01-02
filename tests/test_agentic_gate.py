"""Guard: results/agentic_v1.json must recompute from the tracked export.

Deliberately re-derives the paired vectors from per_question_agentic_v1.jsonl
instead of trusting the launcher, so a join bug there cannot pass this gate.
"""

import hashlib
import json
import math

from retrieveval.paths import REPO_ROOT
from retrieveval.stats import mcnemar_exact, paired_bootstrap_delta

EXPORT = REPO_ROOT / "results" / "per_question_agentic_v1.jsonl"
RESULTS = REPO_ROOT / "results" / "agentic_v1.json"
FROZEN_EXPORT_SHA = "731ace3639215180e6fa043d968cfaa729a71ed35952733fe23686fd936bf8e4"
SCORED = ("answerable", "multi_hop")


def _rows() -> list[dict]:
    text = EXPORT.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_export_sha_pinned():
    assert hashlib.sha256(EXPORT.read_bytes()).hexdigest() == FROZEN_EXPORT_SHA


def test_published_hypotheses_recompute_from_export():
    rows = _rows()
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    cases = (
        ("H5", "agentic-tool-loop", "agentic-oneshot"),
        ("H6", "agentic-tool-loop", "agentic-decompose"),
    )
    for name, arm_a, arm_b in cases:
        published = results["hypotheses"][name]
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


def test_headline_counts_and_process_metrics():
    rows = _rows()

    def correct(arm: str) -> int:
        return sum(1 for r in rows if r["arm"] == arm and r["correct"] is True)

    assert correct("agentic-tool-loop") == 54
    assert correct("agentic-oneshot") == 40
    assert correct("agentic-decompose") == 52
    traps = [r for r in rows if r["arm"] == "agentic-tool-loop-traps"]
    assert len(traps) == 30
    assert sum(1 for r in traps if r["refused"]) == 29
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert results["arms"]["agentic-tool-loop"]["hallucinated_citations"] == 1
    assert results["arms"]["agentic-tool-loop"]["tool_calls_mean"] <= 6.0
