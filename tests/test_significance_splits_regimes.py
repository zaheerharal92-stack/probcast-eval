import numpy as np
import pytest
from scipy import stats

from probcast_eval import (
    block_bootstrap_mean_ci,
    diebold_mariano,
    evaluate_by_regime,
    rolling_origin_splits,
)


def test_dm_detects_clearly_better_forecast():
    rng = np.random.default_rng(2)
    a = np.abs(rng.normal(0, 1.0, 500))
    b = np.abs(rng.normal(0, 2.0, 500))
    res = diebold_mariano(a, b, alternative="less")
    assert res.statistic < 0
    assert res.p_value < 0.001


def test_dm_identical_losses():
    x = np.linspace(0, 1, 50)
    res = diebold_mariano(x, x)
    assert res.p_value == 1.0
    assert res.mean_difference == 0.0


def test_dm_size_under_null():
    rng = np.random.default_rng(3)
    rejections = 0
    trials = 400
    for _ in range(trials):
        a = rng.normal(size=200) ** 2
        b = rng.normal(size=200) ** 2
        if diebold_mariano(a, b).p_value < 0.05:
            rejections += 1
    assert rejections / trials < 0.09


def test_dm_input_checks():
    with pytest.raises(ValueError):
        diebold_mariano([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        diebold_mariano([1, 2, 3], [1, 2, 3], horizon=0)


def test_block_bootstrap_covers_true_mean():
    rng = np.random.default_rng(4)
    # AR(1) series with mean 1.0
    n, phi = 2000, 0.6
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    x += 1.0
    res = block_bootstrap_mean_ci(x, block_length=24, n_boot=1000, seed=0)
    assert res.lower < 1.0 < res.upper
    assert res.lower < res.estimate < res.upper


def test_block_bootstrap_is_reproducible():
    x = np.arange(100, dtype=float)
    a = block_bootstrap_mean_ci(x, 10, n_boot=200, seed=5)
    b = block_bootstrap_mean_ci(x, 10, n_boot=200, seed=5)
    assert (a.lower, a.upper) == (b.lower, b.upper)


def test_rolling_origin_never_leaks():
    splits = list(rolling_origin_splits(100, initial_train=40, test_size=10, gap=2))
    assert len(splits) == 5
    for train, test in splits:
        assert train.max() + 2 < test.min()
        assert len(test) == 10


def test_rolling_origin_sliding_window():
    splits = list(rolling_origin_splits(60, initial_train=20, test_size=10, expanding=False))
    for train, _ in splits:
        assert len(train) == 20


def test_evaluate_by_regime_shows_undercoverage():
    rng = np.random.default_rng(6)
    levels = np.array([0.05, 0.1, 0.5, 0.9, 0.95])
    n = 4000
    regime = np.where(rng.random(n) < 0.2, "constrained", "unconstrained")
    # Forecast assumes unit noise everywhere, but the constrained hours are noisier.
    noise_sd = np.where(regime == "constrained", 2.5, 1.0)
    y = rng.normal(0.0, noise_sd)
    q = np.tile(stats.norm.ppf(levels), (n, 1))
    table = evaluate_by_regime(y, q, levels, regime)
    assert set(table.index) == {"constrained", "unconstrained", "all"}
    assert table.loc["unconstrained", "coverage_90"] == pytest.approx(0.9, abs=0.02)
    assert table.loc["constrained", "coverage_90"] < 0.6
    assert table.loc["constrained", "crps"] > table.loc["unconstrained", "crps"]


def test_evaluate_by_regime_needs_matching_levels():
    with pytest.raises(ValueError):
        evaluate_by_regime([0.0], [[0.0]], [0.5], ["a"], interval_levels=(0.9,))
