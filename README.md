# probcast-eval

Small, tested tools for evaluating probabilistic forecasts, written for energy forecasting but usable for any time series.

Average scores can hide poor performance in the hours that matter most. A forecast can show close to nominal coverage over a whole year while failing badly in a small subset of hours, such as periods when output is limited, extreme weather or ramps. This package makes that kind of check routine: the same scoring rules, interval metrics and significance tests, reported overall and for each operating regime.

## What is included

| Area | Functions |
|---|---|
| Scoring rules | `pinball_loss`, `mean_pinball_loss`, `crps_from_quantiles`, `crps_ensemble` |
| Prediction intervals | `interval_coverage`, `interval_width`, `interval_score` (Winkler) |
| Calibration | `quantile_reliability` |
| Comparing two forecasts | `diebold_mariano` (Newey-West variance, Harvey-Leybourne-Newbold correction), `block_bootstrap_mean_ci` (moving or circular block bootstrap) |
| Leakage-free evaluation | `rolling_origin_splits` (expanding or sliding window, optional gap) |
| Regime-wise reporting | `evaluate_by_regime` |

## Installation

```bash
git clone https://github.com/zaheerharal92-stack/probcast-eval.git
cd probcast-eval
pip install -e ".[test]"
pytest -q
```

Requires Python 3.9+, NumPy, SciPy and pandas.

## Quick example

```python
import numpy as np
from probcast_eval import evaluate_by_regime, crps_from_quantiles, diebold_mariano

levels = np.array([0.05, 0.1, 0.5, 0.9, 0.95])
# y: observations, shape (n,)
# q_model_a, q_model_b: quantile forecasts, shape (n, 5)
# regime: one label per observation, e.g. "limited" / "normal"

table = evaluate_by_regime(y, q_model_a, levels, regime, interval_levels=(0.8, 0.9))
print(table[["n", "crps", "coverage_90", "width_90", "interval_score_90"]])

crps_a = crps_from_quantiles(y, q_model_a, levels)
crps_b = crps_from_quantiles(y, q_model_b, levels)
print(diebold_mariano(crps_a, crps_b, alternative="less"))
```

## Demo

`examples/regime_evaluation_demo.py` builds a synthetic hourly series in which 15% of hours are much harder to predict. A forecast that ignores this still reaches 83% coverage of its 90% interval overall, but only 41% in the difficult hours. A forecast that widens its intervals in those hours restores coverage there, and the improvement is confirmed with a Diebold-Mariano test and a block-bootstrap confidence interval.

```bash
python examples/regime_evaluation_demo.py
```

## Design choices

- Losses are returned per sample, so they can be aggregated by day, site or regime before testing.
- `diebold_mariano` reports a negative statistic when the first forecast has lower loss, and supports one-sided alternatives.
- `block_bootstrap_mean_ci` resamples blocks of consecutive values to respect daily cycles and autocorrelation; a block length of 24 suits hourly data with a daily pattern.
- `rolling_origin_splits` never places test data before or inside the training window, and the `gap` argument mimics the delay between data availability and forecast issue.

## References

- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*, 17(3), 1217–1241.

## Author

Zaheer Ul Hassan, PhD candidate, Beijing University of Posts and Telecommunications (BUPT). Issues and suggestions are welcome.

## License

MIT
