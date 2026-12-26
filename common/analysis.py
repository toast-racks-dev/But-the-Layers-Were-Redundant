"""Estimate paired differences, bootstrap intervals, and exact McNemar p-values."""

import numpy as np
from scipy.stats import binomtest


def paired(a, b, reps=10000, seed=0):
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    d = b.astype(float) - a.astype(float)
    idx = np.random.default_rng(seed).integers(0, len(d), (reps, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return 100 * d.mean(), 100 * lo, 100 * hi, n01, n10, p
