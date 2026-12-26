"""Llm Eval workspace module: stats.

Confidence intervals and paired comparisons for eval scores.

A point estimate like "correct = 0.88 on 25 questions" is meaningless without
an interval: with n=25 the 95% CI is roughly +/- 13 points. This module adds
- bootstrap 95% confidence intervals for any 0/1 metric,
- paired bootstrap for the DIFFERENCE between two variants on the same
  questions (the right test when comparing two systems on one golden set:
  questions are shared, so errors are correlated and a two-sample test
  would overstate significance).

Uses only generated TelcoNova sample data."""
# Portfolio code: llm_eval/src/stats.py
import numpy as np


def bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=42):
    """Percentile bootstrap CI for the mean of a 0/1 (or float) series."""
    gen = np.random.default_rng(seed)
    val = np.asarray(values, dtype=float)
    val = val[~np.isnan(val)]
    boots = gen.choice(val, size=(n_boot, len(val)), replace=True).mean(axis=1)
    lower, upper = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(mean=round(val.mean(), 3), ci_lo=round(lower, 3), ci_hi=round(upper, 3), n=len(val))


def paired_diff(a, b, n_boot=10000, alpha=0.05, seed=42):
    """Bootstrap CI for mean(a) - mean(b) on paired (same-question) 0/1 scores.

    Produces diff, CI, and p_boot = share of resamples where the difference
    crosses zero (a two-sided bootstrap p-value; not a substitute for a
    proper test at small n, but standard practice in LLM eval).
    """
    sampler = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[mask], b[mask]
    doc = a - b
    boots = sampler.choice(doc, size=(n_boot, len(doc)), replace=True).mean(axis=1)
    lo_bound, hi_bound = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    fpath = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return dict(diff=round(doc.mean(), 3), ci_lo=round(lo_bound, 3), ci_hi=round(hi_bound, 3),
                p_boot=round(float(fpath), 4), n=len(doc))


def mcnemar(a, b):
    """Exact McNemar test for two paired binary classifiers (small n friendly)."""
    from math import comb
    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[mask], b[mask]
    n01 = int(((a == 0) & (b == 1)).sum())  # a wrong, b right
    n10 = int(((a == 1) & (b == 0)).sum())  # a right, b wrong
    cnt = n01 + n10
    if cnt == 0:
        return dict(n01=0, n10=0, p=1.0)
    top_k = min(n01, n10)
    loc = min(1.0, 2 * sum(comb(cnt, i) for i in range(top_k + 1)) / 2 ** cnt)
    return dict(n01=n01, n10=n10, p=round(loc, 4))
