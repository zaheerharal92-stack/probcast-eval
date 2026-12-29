"""Scoring rules and interval metrics for probabilistic forecasts.

All functions accept array-like inputs and return plain floats or NumPy arrays.
Quantile forecasts are passed as an array of shape (n_samples, n_quantiles),
with the matching quantile levels in ``quantiles``.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "pinball_loss",
    "mean_pinball_loss",
    "crps_from_quantiles",
    "crps_ensemble",
    "interval_coverage",
    "interval_width",
    "interval_score",
    "quantile_reliability",
]


def _as_quantile_inputs(y, q_pred, quantiles):
    y = np.asarray(y, dtype=float).reshape(-1)
    q_pred = np.asarray(q_pred, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float).reshape(-1)
    if q_pred.ndim == 1:
        q_pred = q_pred.reshape(-1, 1)
    if q_pred.shape != (y.size, quantiles.size):
        raise ValueError(
            f"q_pred must have shape (n_samples, n_quantiles) = ({y.size}, {quantiles.size}), "
            f"got {q_pred.shape}"
        )
    if np.any((quantiles <= 0) | (quantiles >= 1)):
        raise ValueError("quantile levels must lie strictly between 0 and 1")
    return y, q_pred, quantiles


def pinball_loss(y, q_pred, quantiles) -> np.ndarray:
    """Pinball (quantile) loss for every sample and quantile level.

    Returns an array of shape (n_samples, n_quantiles).
    """
    y, q_pred, quantiles = _as_quantile_inputs(y, q_pred, quantiles)
    diff = y[:, None] - q_pred
    return np.maximum(quantiles * diff, (quantiles - 1.0) * diff)


def mean_pinball_loss(y, q_pred, quantiles) -> float:
    """Pinball loss averaged over samples and quantile levels."""
    return float(np.mean(pinball_loss(y, q_pred, quantiles)))


def crps_from_quantiles(y, q_pred, quantiles) -> np.ndarray:
    """Approximate CRPS per sample from a set of quantile forecasts.

    Uses CRPS = 2 * integral of the pinball loss over quantile levels, with the
    integral approximated by the average over the supplied levels. The
    approximation is good when the levels are dense and roughly evenly spaced
    (for example 0.05, 0.10, ..., 0.95).
    """
    return 2.0 * np.mean(pinball_loss(y, q_pred, quantiles), axis=1)


def crps_ensemble(y, ensemble) -> np.ndarray:
    """Exact CRPS per sample for an ensemble (or sample-based) forecast.

    Uses the energy form CRPS = E|X - y| - 0.5 E|X - X'| with the empirical
    distribution of the members. ``ensemble`` has shape (n_samples, n_members).
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    ens = np.asarray(ensemble, dtype=float)
    if ens.ndim != 2 or ens.shape[0] != y.size:
        raise ValueError("ensemble must have shape (n_samples, n_members)")
    term1 = np.mean(np.abs(ens - y[:, None]), axis=1)
    # E|X - X'| computed in O(m log m) per row via sorted members.
    m = ens.shape[1]
    s = np.sort(ens, axis=1)
    weights = 2.0 * np.arange(1, m + 1) - m - 1.0
    term2 = 2.0 * np.sum(weights * s, axis=1) / (m * m)
    return term1 - 0.5 * term2


def interval_coverage(y, lower, upper) -> float:
    """Share of observations inside the closed interval [lower, upper]."""
    y = np.asarray(y, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    return float(np.mean((y >= lower) & (y <= upper)))


def interval_width(lower, upper) -> float:
    """Mean width of the prediction intervals."""
    return float(np.mean(np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)))


def interval_score(y, lower, upper, alpha: float) -> np.ndarray:
    """Interval (Winkler) score per sample for a central (1 - alpha) interval.

    Gneiting and Raftery (2007): width plus 2/alpha times the distance by which
    the observation falls outside the interval. Lower is better.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    y = np.asarray(y, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    below = np.clip(lower - y, 0.0, None)
    above = np.clip(y - upper, 0.0, None)
    return (upper - lower) + (2.0 / alpha) * (below + above)


def quantile_reliability(y, q_pred, quantiles) -> np.ndarray:
    """Observed share of outcomes at or below each forecast quantile.

    For a calibrated forecast the result is close to ``quantiles``.
    """
    y, q_pred, quantiles = _as_quantile_inputs(y, q_pred, quantiles)
    return np.mean(y[:, None] <= q_pred, axis=0)
