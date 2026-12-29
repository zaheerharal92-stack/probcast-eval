"""probcast-eval: evaluation tools for probabilistic forecasts."""

from .metrics import (
    crps_ensemble,
    crps_from_quantiles,
    interval_coverage,
    interval_score,
    interval_width,
    mean_pinball_loss,
    pinball_loss,
    quantile_reliability,
)
from .regimes import evaluate_by_regime
from .significance import block_bootstrap_mean_ci, diebold_mariano
from .splits import rolling_origin_splits

__version__ = "0.1.0"

__all__ = [
    "pinball_loss",
    "mean_pinball_loss",
    "crps_from_quantiles",
    "crps_ensemble",
    "interval_coverage",
    "interval_width",
    "interval_score",
    "quantile_reliability",
    "diebold_mariano",
    "block_bootstrap_mean_ci",
    "rolling_origin_splits",
    "evaluate_by_regime",
]
