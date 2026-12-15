"""Forecast losses and comparison tests (Patton 2011: QLIKE and MSE are robust to noisy proxies)."""

from __future__ import annotations

import numpy as np
from scipy import stats


def qlike(y: np.ndarray, f: np.ndarray) -> np.ndarray:
    r = y / f
    return r - np.log(r) - 1


def mse(y, f):
    return (y - f) ** 2


def diebold_mariano(l1: np.ndarray, l2: np.ndarray, h: int = 1) -> tuple[float, float]:
    """DM test on loss differential d = l1 - l2 with Newey-West variance (lag h-1, min 1).

    Negative statistic => model 1 has lower loss. Returns (stat, two-sided p-value).
    """
    d = np.asarray(l1) - np.asarray(l2)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 30:
        return np.nan, np.nan
    dc = d - d.mean()
    lag = max(h - 1, 1)
    gamma0 = dc @ dc / n
    var = gamma0 + 2 * sum((1 - k / (lag + 1)) * (dc[k:] @ dc[:-k] / n) for k in range(1, lag + 1))
    stat = d.mean() / np.sqrt(var / n)
    return float(stat), float(2 * stats.norm.sf(abs(stat)))
