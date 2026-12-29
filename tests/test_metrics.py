import numpy as np
import pytest
from scipy import stats

from probcast_eval import (
    crps_ensemble,
    crps_from_quantiles,
    interval_coverage,
    interval_score,
    interval_width,
    mean_pinball_loss,
    pinball_loss,
    quantile_reliability,
)


def gaussian_crps(y, mu, sigma):
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def test_pinball_by_hand():
    y = np.array([1.0, 3.0])
    q = np.array([[2.0], [2.0]])
    loss = pinball_loss(y, q, [0.9])
    # y below quantile: (0.9 - 1) * (1 - 2) = 0.1; above: 0.9 * (3 - 2) = 0.9
    np.testing.assert_allclose(loss[:, 0], [0.1, 0.9])
    assert mean_pinball_loss(y, q, [0.9]) == pytest.approx(0.5)


def test_pinball_shape_check():
    with pytest.raises(ValueError):
        pinball_loss([1.0, 2.0], [[1.0, 2.0]], [0.1, 0.9])


def test_crps_ensemble_matches_gaussian():
    rng = np.random.default_rng(0)
    y = np.array([0.0, 1.5, -2.0])
    ens = rng.normal(0.0, 1.0, size=(3, 20000))
    expected = gaussian_crps(y, 0.0, 1.0)
    np.testing.assert_allclose(crps_ensemble(y, ens), expected, atol=0.02)


def test_crps_ensemble_single_member_is_absolute_error():
    y = np.array([1.0, 4.0])
    ens = np.array([[3.0], [1.0]])
    np.testing.assert_allclose(crps_ensemble(y, ens), [2.0, 3.0])


def test_crps_from_dense_quantiles_matches_gaussian():
    levels = np.linspace(0.005, 0.995, 199)
    y = np.array([0.3, -1.2])
    q = np.tile(stats.norm.ppf(levels), (2, 1))
    np.testing.assert_allclose(crps_from_quantiles(y, q, levels), gaussian_crps(y, 0, 1), atol=0.01)


def test_interval_metrics():
    y = np.array([0.0, 2.0, 5.0])
    lower = np.array([-1.0, 0.0, 0.0])
    upper = np.array([1.0, 1.0, 4.0])
    assert interval_coverage(y, lower, upper) == pytest.approx(1 / 3)
    assert interval_width(lower, upper) == pytest.approx((2 + 1 + 4) / 3)
    score = interval_score(y, lower, upper, alpha=0.2)
    # widths 2, 1, 4; penalties 0, (2/0.2)*1 = 10, (2/0.2)*1 = 10
    np.testing.assert_allclose(score, [2.0, 11.0, 14.0])


def test_reliability_of_calibrated_forecast():
    rng = np.random.default_rng(1)
    levels = np.array([0.1, 0.5, 0.9])
    y = rng.normal(size=50000)
    q = np.tile(stats.norm.ppf(levels), (y.size, 1))
    np.testing.assert_allclose(quantile_reliability(y, q, levels), levels, atol=0.01)
