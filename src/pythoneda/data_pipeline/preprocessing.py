from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler

WINDOW_SIZES = (10, 20, 50)


@dataclass
class TimeSeriesSplit:
    """Result of a chronological train/test(/val) split."""

    train: pd.DataFrame
    test: pd.DataFrame
    val: pd.DataFrame | None = None


def split_train_test(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    val_size: float = 0.0,
) -> TimeSeriesSplit:
    """Split a time-sorted DataFrame chronologically (no shuffling).

    Order: [train | val | test]
    """
    n = len(df)
    n_test = int(n * test_size)
    n_val = int(n * val_size)
    n_train = n - n_test - n_val

    if n_train <= 0:
        message = 'Not enough data for the requested split sizes.'
        raise ValueError(message)

    train = df.iloc[:n_train]
    val = df.iloc[n_train : n_train + n_val] if n_val > 0 else None
    test = df.iloc[n_train + n_val :]

    return TimeSeriesSplit(train=train, test=test, val=val)


@dataclass
class NormalizationResult:
    """Holds the scaler together with the transformed arrays."""

    scaler: StandardScaler
    train: NDArray[np.float64]
    test: NDArray[np.float64]
    val: NDArray[np.float64] | None
    feature_columns: list[str]


def normalize(
    split: TimeSeriesSplit,
    feature_columns: list[str],
) -> NormalizationResult:
    """StandardScaler fitted exclusively on the training set.

    Returns numpy arrays (train, test, optionally val) plus the fitted
    scaler (needed later for inverse-transforming predictions).
    """
    scaler = StandardScaler()
    train_arr = scaler.fit_transform(split.train[feature_columns].to_numpy())
    test_arr = scaler.transform(split.test[feature_columns].to_numpy())
    val_arr = (
        scaler.transform(split.val[feature_columns].to_numpy()) if split.val is not None else None
    )

    return NormalizationResult(
        scaler=scaler,
        train=train_arr,
        test=test_arr,
        val=val_arr,
        feature_columns=feature_columns,
    )


@dataclass
class WindowedDataset:
    """X has shape (n_samples, window_size, n_features), y is (n_samples,)."""

    x: NDArray[np.float64]
    y: NDArray[np.float64]
    window_size: int


def create_windows(
    data: NDArray[np.float64],
    window_size: int,
    *,
    target_col_idx: int = 0,
    seed: NDArray[np.float64] | None = None,
) -> WindowedDataset:
    """Slide a window over *data* and predict the next value of target_col_idx.

    If *seed* is provided, it is prepended to *data* so the first window
    starts at data[0] instead of data[window_size]. This allows a complete
    prediction for every row in *data* without losing the first window_size rows.
    """
    if seed is not None:
        # only need the last window_size rows of the seed
        data = np.concatenate([seed[-window_size:], data], axis=0)

    if window_size >= len(data):
        message = f'window_size ({window_size}) must be < data length ({len(data)}).'
        raise ValueError(message)

    n_samples = len(data) - window_size
    n_features = data.shape[1]

    x = np.empty((n_samples, window_size, n_features), dtype=np.float64)
    y = np.empty(n_samples, dtype=np.float64)

    for i in range(n_samples):
        x[i] = data[i : i + window_size]
        y[i] = data[i + window_size, target_col_idx]

    return WindowedDataset(x=x, y=y, window_size=window_size)


def build_datasets_for_all_windows(
    norm: NormalizationResult,
    *,
    target_col: str = 'open',
    window_sizes: tuple[int, ...] = WINDOW_SIZES,
) -> dict[int, dict[str, WindowedDataset]]:
    """Build windowed (X, y) pairs for every requested window size.

    Returns ``{window_size: {"train": ..., "test": ..., ("val": ...)}}``.
    The test (and val) sets use the preceding split as seed so no observations
    are lost to the initial window.
    """
    target_idx = norm.feature_columns.index(target_col)

    # seed for val = end of train; seed for test = end of val (or train)
    val_seed = norm.train
    test_seed = norm.val if norm.val is not None else norm.train

    result: dict[int, dict[str, WindowedDataset]] = {}

    for ws in window_sizes:
        entry: dict[str, WindowedDataset] = {
            'train': create_windows(norm.train, ws, target_col_idx=target_idx),
            'test': create_windows(norm.test, ws, target_col_idx=target_idx, seed=test_seed),
        }
        if norm.val is not None:
            entry['val'] = create_windows(norm.val, ws, target_col_idx=target_idx, seed=val_seed)
        result[ws] = entry

    return result
