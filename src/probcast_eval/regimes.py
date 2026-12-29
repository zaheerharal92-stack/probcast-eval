"""Evaluate probabilistic forecasts separately for different operating regimes.

Average scores can hide poor performance in a small but important subset of
hours, for example hours when output was limited, extreme weather or ramps.
``evaluate_by_regime`` reports the same metrics for each regime label so such
differences become visible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import (
    crps_from_quantiles,
    interval_coverage,
    interval_score,
    interval_width,
    mean_pinball_loss,
)

__all__ = ["evaluate_by_regime"]


def _central_interval(quantiles: np.ndarray, level: float) -> tuple[int, int]:
    lo_q = (1.0 - level) / 2.0
    hi_q = 1.0 - lo_q
    lo = np.where(np.isclose(quantiles, lo_q))[0]
    hi = np.where(np.isclose(quantiles, hi_q))[0]
    if lo.size == 0 or hi.size == 0:
        raise ValueError(
            f"quantile levels {lo_q:.3f} and {hi_q:.3f} are needed for a {level:.0%} interval"
        )
    return int(lo[0]), int(hi[0])


def evaluate_by_regime(
    y,
    q_pred,
    quantiles,
    regimes,
    interval_levels=(0.8, 0.9),
    include_all: bool = True,
) -> pd.DataFrame:
    """Metrics per regime label for quantile forecasts.

    Parameters
    ----------
    y : observations, shape (n,).
    q_pred : quantile forecasts, shape (n, n_quantiles).
    quantiles : quantile levels matching the columns of ``q_pred``.
    regimes : one label per observation (for example "constrained" and
        "unconstrained").
    interval_levels : central interval levels to report; the matching lower
        and upper quantile levels must be present in ``quantiles``.
    include_all : add a row named "all" for the whole sample.

    Returns
    -------
    DataFrame with one row per regime: sample count and share, mean pinball
    loss, approximate CRPS, and coverage, mean width and interval score for
    each interval level.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    q_pred = np.asarray(q_pred, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float).reshape(-1)
    regimes = np.asarray(regimes).reshape(-1)
    if regimes.size != y.size:
        raise ValueError("regimes must have one label per observation")

    bounds = {lvl: _central_interval(quantiles, lvl) for lvl in interval_levels}
    groups = [(str(r), regimes == r) for r in pd.unique(regimes)]
    if include_all:
        groups.append(("all", np.ones_like(y, dtype=bool)))

    rows = []
    for name, mask in groups:
        yy, qq = y[mask], q_pred[mask]
        row = {
            "regime": name,
            "n": int(mask.sum()),
            "share": float(mask.mean()),
            "pinball": mean_pinball_loss(yy, qq, quantiles),
            "crps": float(np.mean(crps_from_quantiles(yy, qq, quantiles))),
        }
        for lvl, (i_lo, i_hi) in bounds.items():
            tag = f"{int(round(lvl * 100))}"
            lower, upper = qq[:, i_lo], qq[:, i_hi]
            row[f"coverage_{tag}"] = interval_coverage(yy, lower, upper)
            row[f"width_{tag}"] = interval_width(lower, upper)
            row[f"interval_score_{tag}"] = float(np.mean(interval_score(yy, lower, upper, 1.0 - lvl)))
        rows.append(row)
    return pd.DataFrame(rows).set_index("regime")
