"""Significance helpers for the frozen studies (stdlib + numpy; no scipy).

Exact McNemar is a binomial tail sum, Holm is a running max over sorted
p-values, and the paired bootstrap is joint index resampling.
Fixed-seed runs are bit-for-bit reproducible, so CI can recompute every
published number from the tracked per-question export.
"""

from __future__ import annotations

import math

import numpy as np

ALPHA = 0.05
N_BOOT = 10_000
SEED = 88


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant-pair counts.

    b: questions correct under system A only; c: correct under B only.
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni family-wise adjusted p-values, input order preserved."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def paired_bootstrap_delta(
    yes_a: list[bool] | np.ndarray,
    yes_b: list[bool] | np.ndarray,
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    alpha: float = ALPHA,
) -> dict:
    """Percentile CI for accuracy(A) - accuracy(B), resampling questions jointly."""
    a = np.asarray(yes_a, dtype=bool)
    b = np.asarray(yes_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("paired vectors must have equal length")
    if a.size == 0:
        raise ValueError("paired vectors must be non-empty")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    deltas = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo, hi = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
    return {
        "n": int(a.size),
        "acc_a": float(a.mean()),
        "acc_b": float(b.mean()),
        "delta": float(a.mean() - b.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "alpha": alpha,
        "n_boot": n_boot,
        "seed": seed,
    }


def cohens_kappa(r1: list, r2: list) -> float:
    """Nominal Cohen's kappa between two equally-long label vectors."""
    if len(r1) != len(r2) or not r1:
        raise ValueError("kappa needs two equally-long, non-empty label vectors")
    n = len(r1)
    observed = sum(x == y for x, y in zip(r1, r2)) / n
    labels = set(r1) | set(r2)
    expected = sum(
        (sum(x == label for x in r1) / n) * (sum(y == label for y in r2) / n) for label in labels
    )
    if expected == 1.0:
        return 1.0
    return (observed - 1.0 * expected) / (1.0 - expected)
