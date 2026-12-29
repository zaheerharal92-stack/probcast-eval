"""Tests for comparing the accuracy of two forecasts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

__all__ = ["DMResult", "diebold_mariano", "BootstrapResult", "block_bootstrap_mean_ci"]


@dataclass(frozen=True)
class DMResult:
    statistic: float
    p_value: float
    mean_difference: float
    n: int
    horizon: int


def _long_run_variance(d: np.ndarray, max_lag: int) -> float:
    """Newey-West (Bartlett kernel) long-run variance of a series."""
    n = d.size
    dc = d - d.mean()
    lrv = np.dot(dc, dc) / n
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        cov = np.dot(dc[lag:], dc[:-lag]) / n
        lrv += 2.0 * weight * cov
    return float(lrv)


def diebold_mariano(loss_a, loss_b, horizon: int = 1, alternative: str = "two-sided") -> DMResult:
    """Diebold-Mariano test of equal predictive accuracy.

    ``loss_a`` and ``loss_b`` are per-period losses of two forecasts on the
    same targets (for example pinball loss or CRPS per forecast issue). The
    loss differential is d = loss_a - loss_b, so a negative statistic means
    forecast A has lower loss.

    The variance uses a Newey-West estimator with ``horizon - 1`` lags, and
    the statistic includes the Harvey, Leybourne and Newbold (1997)
    small-sample correction, compared with a Student t distribution with
    n - 1 degrees of freedom.

    alternative: "two-sided", "less" (A better than B) or "greater".
    """
    a = np.asarray(loss_a, dtype=float).reshape(-1)
    b = np.asarray(loss_b, dtype=float).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("loss_a and loss_b must have the same length")
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    mask = np.isfinite(a) & np.isfinite(b)
    d = a[mask] - b[mask]
    n = d.size
    if n < 3:
        raise ValueError("need at least 3 paired losses")

    mean_d = float(d.mean())
    lrv = _long_run_variance(d, max_lag=horizon - 1)
    if lrv <= 0:
        # Identical (or perfectly offset) losses: no evidence of a difference.
        return DMResult(0.0 if mean_d == 0 else np.sign(mean_d) * np.inf,
                        1.0 if mean_d == 0 else 0.0, mean_d, n, horizon)

    dm = mean_d / np.sqrt(lrv / n)
    correction = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat = float(dm * correction)
    dist = stats.t(df=n - 1)
    if alternative == "two-sided":
        p = 2.0 * dist.sf(abs(stat))
    elif alternative == "less":
        p = dist.cdf(stat)
    elif alternative == "greater":
        p = dist.sf(stat)
    else:
        raise ValueError("alternative must be 'two-sided', 'less' or 'greater'")
    return DMResult(stat, float(p), mean_d, n, horizon)


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    lower: float
    upper: float
    block_length: int
    n_boot: int


def block_bootstrap_mean_ci(
    x,
    block_length: int,
    n_boot: int = 2000,
    confidence: float = 0.95,
    circular: bool = True,
    seed: int | None = None,
) -> BootstrapResult:
    """Percentile confidence interval for the mean of a dependent series.

    Resamples blocks of consecutive values (moving or circular block
    bootstrap), which keeps short-range autocorrelation such as daily cycles.
    A typical use is the mean loss difference between two forecasts.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        raise ValueError("need at least 2 finite values")
    if not 1 <= block_length <= n:
        raise ValueError("block_length must be between 1 and the series length")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_length))
    max_start = n if circular else n - block_length + 1
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(block_length)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :n]
    if circular:
        idx = idx % n
    means = x[idx].mean(axis=1)

    tail = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return BootstrapResult(float(x.mean()), float(lo), float(hi), block_length, n_boot)
