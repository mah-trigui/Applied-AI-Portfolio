# Portfolio: applied AI project module
"""Confidence intervals and paired comparisons for eval scores.

A point estimate like "correct = 0.88 on 25 questions" is meaningless without
an interval: with n=25 the 95% CI is roughly +/- 13 points. This module adds
- bootstrap 95% confidence intervals for any 0/1 metric,
- paired bootstrap for the DIFFERENCE between two variants on the same
  questions (the right test when comparing two systems on one golden set:
  questions are shared, so errors are correlated and a two-sample test
  would overstate significance).
"""
import numpy as np


def bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=42):
    """Percentile bootstrap CI for the mean of a 0/1 (or float) series."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    boots = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(mean=round(v.mean(), 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3), n=len(v))


def paired_diff(a, b, n_boot=10000, alpha=0.05, seed=42):
    """Bootstrap CI for mean(a) - mean(b) on paired (same-question) 0/1 scores.

    Returns diff, CI, and p_boot = share of resamples where the difference
    crosses zero (a two-sided bootstrap p-value; not a substitute for a
    proper test at small n, but standard practice in LLM eval).
    """
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[mask], b[mask]
    d = a - b
    boots = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return dict(diff=round(d.mean(), 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3),
                p_boot=round(float(p), 4), n=len(d))


def mcnemar(a, b):
    """Exact McNemar test for two paired binary classifiers (small n friendly)."""
    from math import comb
    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[mask], b[mask]
    n01 = int(((a == 0) & (b == 1)).sum())  # a wrong, b right
    n10 = int(((a == 1) & (b == 0)).sum())  # a right, b wrong
    n = n01 + n10
    if n == 0:
        return dict(n01=0, n10=0, p=1.0)
    k = min(n01, n10)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return dict(n01=n01, n10=n10, p=round(p, 4))
