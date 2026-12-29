"""Time-ordered train/test splits that never let the future leak into training."""

from __future__ import annotations

from typing import Iterator

import numpy as np

__all__ = ["rolling_origin_splits"]


def rolling_origin_splits(
    n_samples: int,
    initial_train: int,
    test_size: int,
    step: int | None = None,
    gap: int = 0,
    expanding: bool = True,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) pairs for rolling-origin evaluation.

    Parameters
    ----------
    n_samples : length of the time-ordered dataset.
    initial_train : size of the first training window.
    test_size : number of samples in each test block (for example 24 for one
        day of hourly forecasts).
    step : how far the origin moves each time; defaults to ``test_size``.
    gap : samples skipped between the end of training and the test block, to
        mimic the delay between data availability and forecast issue.
    expanding : if True the training window grows; if False it slides with a
        fixed length of ``initial_train``.
    """
    if min(n_samples, initial_train, test_size) <= 0:
        raise ValueError("n_samples, initial_train and test_size must be positive")
    if gap < 0:
        raise ValueError("gap must be non-negative")
    step = test_size if step is None else step
    if step <= 0:
        raise ValueError("step must be positive")

    train_end = initial_train
    while train_end + gap + test_size <= n_samples:
        train_start = 0 if expanding else train_end - initial_train
        train_idx = np.arange(train_start, train_end)
        test_start = train_end + gap
        test_idx = np.arange(test_start, test_start + test_size)
        yield train_idx, test_idx
        train_end += step
