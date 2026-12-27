"""Offline tests for the study aggregation math."""

from __future__ import annotations

from retrieveval.analysis import row_tokens, summarize_arm


def _row(slice_: str, verdict: dict, prompt: int = 100) -> dict:
    return {
        "slice": slice_,
        "verdict": verdict,
        "usage": {"usage": {"prompt_tokens": prompt, "completion_tokens": 50}},
        "judge_usage": {"usage": {"prompt_tokens": 10, "completion_tokens": 5}},
    }


def test_row_tokens_sums_answer_and_judge() -> None:
    assert row_tokens(_row("answerable", {})) == (110, 55)


def test_summarize_arm_basic() -> None:
    rows = [
        _row("answerable", {"correct": True, "refused": False}, prompt=1000),
        _row("answerable", {"correct": False, "refused": True, "mechanical": True}),
        _row("multi_hop", {"correct": True, "refused": False}),
        _row("trap", {"refused": True, "mechanical": True}),
        _row("trap", {"refused": False}),
    ]
    s = summarize_arm(rows)
    assert s["n_answerable"] == 3
    assert s["n_traps"] == 2
    assert abs(s["correct_rate"] - 2 / 3) < 1e-9
    assert abs(s["false_confidence_rate"] - 0.5) < 1e-9
    assert s["n_judge_calls"] == 3  # answered answerables + the answered trap
    assert s["n_mechanical_verdicts"] == 2
    # prompt per row = row prompt + judge prompt; row 1: 1000+10, others: 110
    assert s["prompt_tokens_per_q"] == (1010 + 110 + 110 + 110 + 110) / 5
    assert s["tokens_per_correct"] == ((1010 + 110 + 110 + 110 + 110) + 5 * 55) / 2


def test_cache_aware_billed_cost_includes_scan_sidecar() -> None:
    row = {
        "slice": "answerable",
        "verdict": {"correct": True, "refused": False},
        "usage": {
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 5,
                "prompt_cache_hit_tokens": 40,
                "prompt_cache_miss_tokens": 60,
            }
        },
        "judge_usage": {"usage": {"prompt_tokens": 10, "completion_tokens": 5}},
    }
    map_usage = {
        "usage": {
            "prompt_tokens": 300,
            "completion_tokens": 50,
            "prompt_cache_hit_tokens": 100,
            "prompt_cache_miss_tokens": 200,
        }
    }
    s = summarize_arm([row], extra_usage=map_usage)
    assert s["prompt_tokens_per_q"] == 410
    assert s["prompt_cache_hit_tokens"] == 140
    assert s["prompt_cache_miss_tokens"] == 270
    expected = (140 * 0.003 + 270 * 0.15 + 60 * 0.60) / 1_000_000
    assert abs(s["estimated_billed_usd_offpeak"] - expected) < 1e-12
    assert s["estimated_billed_usd_per_correct"] == s["estimated_billed_usd_offpeak"]


def test_summarize_arm_decompositions() -> None:
    rows = [
        {**_row("answerable", {"correct": True, "refused": False}), "gold": {"gold_present": True}},
        {
            **_row("answerable", {"correct": False, "refused": True}),
            "gold": {"gold_present": False},
        },
        {
            **_row("answerable", {"correct": False, "refused": True}),
            "gold": {"gold_present": False},
        },
        {
            **_row("answerable", {"correct": True, "refused": False}),
            "position": "middle",
            "depth": 0.5,
        },
    ]
    s = summarize_arm(rows)
    g = s["by_gold_present"]
    assert g["present"]["n"] == 1 and g["present"]["correct"] == 1
    assert g["absent"]["n"] == 2 and g["absent"]["refused"] == 2
    assert s["by_position"]["middle"] == {"n": 1, "correct": 1}
