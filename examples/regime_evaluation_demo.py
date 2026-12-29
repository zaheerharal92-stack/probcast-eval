"""Synthetic demo: a forecast that looks calibrated overall but fails in a small regime.

Two quantile forecasts of the same target are compared:
  * "naive" assumes the same uncertainty in every hour;
  * "regime-aware" widens its intervals in the hours labelled "limited".

The script prints metrics by regime, a Diebold-Mariano test on CRPS, and a
block-bootstrap confidence interval for the mean CRPS difference.

Run with:  python examples/regime_evaluation_demo.py
"""

import numpy as np
from scipy import stats

from probcast_eval import (
    block_bootstrap_mean_ci,
    crps_from_quantiles,
    diebold_mariano,
    evaluate_by_regime,
)

rng = np.random.default_rng(42)
levels = np.round(np.arange(0.05, 0.96, 0.05), 2)

n_days, hours = 120, 24
n = n_days * hours
t = np.arange(n)
signal = 0.5 + 0.3 * np.sin(2 * np.pi * t / hours)

# About 15% of hours fall in a "limited" regime where the target is far less predictable.
limited = rng.random(n) < 0.15
regime = np.where(limited, "limited", "normal")
noise_sd = np.where(limited, 0.25, 0.08)
y = signal + rng.normal(0.0, noise_sd)

z = stats.norm.ppf(levels)
naive = signal[:, None] + 0.08 * z[None, :]
aware = signal[:, None] + noise_sd[:, None] * z[None, :]

for name, q in [("naive", naive), ("regime-aware", aware)]:
    print(f"\n=== {name} forecast ===")
    table = evaluate_by_regime(y, q, levels, regime, interval_levels=(0.8, 0.9))
    cols = ["n", "share", "crps", "coverage_90", "width_90", "interval_score_90"]
    print(table[cols].round(3).to_string())

crps_naive = crps_from_quantiles(y, naive, levels)
crps_aware = crps_from_quantiles(y, aware, levels)

# Compare daily mean CRPS to respect the 24-hour forecast issue.
daily_naive = crps_naive.reshape(n_days, hours).mean(axis=1)
daily_aware = crps_aware.reshape(n_days, hours).mean(axis=1)
dm = diebold_mariano(daily_aware, daily_naive, horizon=1, alternative="less")
print(f"\nDiebold-Mariano (aware vs naive, daily CRPS): stat = {dm.statistic:.2f}, p = {dm.p_value:.4f}")

ci = block_bootstrap_mean_ci(crps_aware - crps_naive, block_length=24, n_boot=2000, seed=0)
print(f"Mean hourly CRPS difference: {ci.estimate:.4f} (95% CI {ci.lower:.4f} to {ci.upper:.4f})")
