"""Measuring targeting on a randomized experiment.

For the customers a policy would email (the top k% by its score), compare the visit rate of
those who were in fact emailed with those who were not. Because assignment was random, the
difference is the email's causal effect on that group, with no model involved. Multiplying by
the group size gives incremental visits: visits that happened because of the email.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def incremental_at(score: np.ndarray, t: np.ndarray, y: np.ndarray, frac: float) -> float:
    """Incremental visits per 1,000 customers emailed, when emailing the top `frac` by score."""
    n = max(1, round(frac * len(score)))
    top = np.argsort(-score, kind="stable")[:n]
    tt, yy = t[top], y[top]
    if tt.sum() == 0 or (1 - tt).sum() == 0:
        return float("nan")
    return float(1000.0 * (yy[tt == 1].mean() - yy[tt == 0].mean()))


def qini_curve(score: np.ndarray, t: np.ndarray, y: np.ndarray, points: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Qini curve: cumulative incremental responders as more customers are targeted
    (Radcliffe 2007), with the control count rescaled to the treated count."""
    order = np.argsort(-score, kind="stable")
    t, y = t[order], y[order]
    ct, cc = np.cumsum(t), np.cumsum(1 - t)
    yt, yc = np.cumsum(y * t), np.cumsum(y * (1 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = yt - np.where(cc > 0, yc * ct / cc, 0.0)
    idx = np.linspace(0, len(score) - 1, points).astype(int)
    return (idx + 1) / len(score), q[idx]


def qini_coefficient(score: np.ndarray, t: np.ndarray, y: np.ndarray) -> float:
    """Area between the model's Qini curve and the random-targeting diagonal, as a fraction of
    the total incremental responders (0 = no better than random)."""
    x, q = qini_curve(score, t, y, points=200)
    total = q[-1]
    if total == 0:
        return 0.0
    return float(np.trapezoid(q - x * total, x) / abs(total))


@dataclass(frozen=True)
class Interval:
    value: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.value:.1f} [{self.low:.1f}, {self.high:.1f}]"


def bootstrap(score: np.ndarray, t: np.ndarray, y: np.ndarray, frac: float, n: int = 500, seed: int = 0) -> Interval:
    """Incremental visits per 1,000 at `frac`, with a 95% percentile bootstrap interval
    (resampling customers)."""
    rng = np.random.default_rng(seed)
    point = incremental_at(score, t, y, frac)
    draws = []
    for _ in range(n):
        i = rng.integers(0, len(score), len(score))
        draws.append(incremental_at(score[i], t[i], y[i], frac))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return Interval(point, float(lo), float(hi))


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, t: np.ndarray, y: np.ndarray, frac: float, n: int = 500, seed: int = 0) -> Interval:
    """Difference in incremental visits per 1,000 between two scorers on the same resamples."""
    rng = np.random.default_rng(seed)
    point = incremental_at(a, t, y, frac) - incremental_at(b, t, y, frac)
    draws = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        draws.append(incremental_at(a[i], t[i], y[i], frac) - incremental_at(b[i], t[i], y[i], frac))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return Interval(point, float(lo), float(hi))
