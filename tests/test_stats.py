"""Known-answer tests for the pure-python stats helpers."""

import math

import pytest

from retrieveval.stats import cohens_kappa, holm, mcnemar_exact, paired_bootstrap_delta


def test_mcnemar_exact_textbook_value():
    # b=2, c=8: p = 2 * P(X <= 2 | Bin(10, 0.5)) = 2 * 56/1024
    assert math.isclose(mcnemar_exact(2, 8), 112 / 1024)


def test_mcnemar_exact_all_discordant_one_way():
    assert math.isclose(mcnemar_exact(0, 12), 2 / 4096)


def test_mcnemar_exact_no_discordant_pairs():
    assert mcnemar_exact(0, 0) == 1.0


def test_holm_known_example():
    adjusted = holm([0.01, 0.03, 0.04])
    assert math.isclose(adjusted[0], 0.03)
    assert math.isclose(adjusted[1], 0.06)
    assert math.isclose(adjusted[2], 0.06)


def test_holm_caps_at_one_and_keeps_order():
    assert holm([0.5, 0.9]) == [1.0, 1.0]


def test_bootstrap_seed_determinism():
    a = [True] * 80 + [False] * 20
    b = [True] * 70 + [False] * 30
    assert paired_bootstrap_delta(a, b) == paired_bootstrap_delta(a, b)


def test_bootstrap_ci_brackets_point_delta():
    a = [True] * 80 + [False] * 20
    b = [True] * 70 + [False] * 30
    out = paired_bootstrap_delta(a, b)
    assert out["ci_low"] <= out["delta"] <= out["ci_high"]
    assert math.isclose(out["delta"], 0.1)


def test_bootstrap_clear_signal_excludes_zero():
    out = paired_bootstrap_delta([True] * 30, [False] * 30)
    assert out["ci_low"] > 0.0


def test_bootstrap_identical_systems_straddle_zero():
    a = [True] * 80 + [False] * 20
    out = paired_bootstrap_delta(a, list(a))
    assert out["ci_low"] <= 0.0 <= out["ci_high"]


def test_bootstrap_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        paired_bootstrap_delta([True, False], [True])


def test_kappa_partial_agreement():
    # observed agreement 0.75, expected 0.5 -> kappa 0.5
    assert math.isclose(cohens_kappa([1, 1, 0, 0], [1, 0, 0, 0]), 0.5)


def test_kappa_perfect_agreement():
    assert cohens_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0
