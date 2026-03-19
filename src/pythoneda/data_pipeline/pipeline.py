"""Full data pipeline -- run with: python -m pythoneda.pipeline

Steps:
  1. Load raw CSV data
  2. Visualize + describe features
  3. Time-based train/test split
  4. Normalize (StandardScaler, fit on train only)
  5. Windowing (sizes 10, 20, 50)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import RobustScaler

from pythoneda.data_pipeline.data_utils import (
    compute_returns,
    create_overview_plots,
    load_data,
)
from pythoneda.data_pipeline.preprocessing import (
    WINDOW_SIZES,
    build_datasets_for_all_windows,
    normalize,
    split_train_test,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
RAW_DATA_DIR = PROJECT_ROOT / 'data' / 'raw'
FIGURE_DIR = PROJECT_ROOT / 'paper' / 'figures'
FEATURE_COLUMNS = ['open', 'high', 'low', 'close', 'volume']
TARGET_COLUMN = 'open'
TEST_SIZE = 0.2
VAL_SIZE = 0.1


def _banner(step: int, title: str) -> None:
    print(f'\n{"=" * 60}')
    print(f'  Step {step} - {title}')
    print(f'{"=" * 60}\n')


# -- Step 1: Load -------------------------------------------------------------


def step_load(source: Path = RAW_DATA_DIR, ticker: str = 'AAPL') -> pd.DataFrame:
    _banner(1, 'Load data')
    df = load_data(source, date_column='date', ticker=ticker)
    print(f'  Ticker: {ticker}')
    print(f'  Loaded {len(df)} rows, {len(df.columns)} columns')
    print(f'  Date range: {df["date"].min()} -> {df["date"].max()}')
    print(f'  Columns: {list(df.columns)}')
    print(f'\n  Missing values AFTER forward-fill + dropna:\n{df.isna().sum().to_string()}')
    return df


# -- Step 2: Visualize + feature description -----------------------------------


def step_visualize(df: pd.DataFrame, ticker: str = 'AAPL') -> None:
    _banner(2, 'Visualize & describe features')

    paths = create_overview_plots(
        df,
        date_column='date',
        price_column=TARGET_COLUMN,
        test_size=TEST_SIZE,
        name_prefix=ticker,
        output_dir=FIGURE_DIR / ticker,
    )
    for name, p in paths.items():
        print(f'  Saved: {p}  ({name})')

    df_ret = compute_returns(df, price_column=TARGET_COLUMN)
    print('\n  -- Feature summary (numerical) --')
    print(df[FEATURE_COLUMNS].describe().to_string())

    print('\n  -- Key observations --')
    print(
        f'  * Return std = {df_ret["return"].std():.4f}, '
        f'skew = {df_ret["return"].skew():.2f}, '
        f'kurtosis = {df_ret["return"].kurtosis():.2f}'
    )


# -- Step 3 + 5: Split THEN Normalize -----------------------------------------


def step_split_and_normalize(df: pd.DataFrame) -> dict[str, Any]:
    _banner(3, 'Train/Test split (time-based) + Normalization')

    split = split_train_test(df, test_size=TEST_SIZE, val_size=VAL_SIZE)
    print(f'  Train : {len(split.train)} rows')
    if split.val is not None:
        print(f'  Val   : {len(split.val)} rows')
    print(f'  Test  : {len(split.test)} rows')

    norm = normalize(split, feature_columns=FEATURE_COLUMNS)
    print('\n  StandardScaler fitted on TRAINING set only (no leakage).')
    print(f'  Scaler mean_ : {dict(zip(FEATURE_COLUMNS, norm.scaler.mean_, strict=True))}')
    print(f'  Scaler scale_ : {dict(zip(FEATURE_COLUMNS, norm.scaler.scale_, strict=True))}')
    print(f'  Normalized train shape: {norm.train.shape}')
    print(f'  Normalized test  shape: {norm.test.shape}')
    if norm.val is not None:
        print(f'  Normalized val   shape: {norm.val.shape}')

    return {'split': split, 'norm': norm}


# -- Step 4: Windowing ---------------------------------------------------------


def create_windowed_data_hybrid(
    df_split: pd.DataFrame, window_size: int = 20, lag: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Creates windows using both Price Levels and Log-Returns.

    Args:
        df_split: Dataframe with required price and volume columns.
        window_size: Number of past time steps for each window.
        lag: Future step offset to determine the target label.

    Returns:
        Tensors for features (X) and binary targets (y).
    """
    df_split = df_split.copy()

    # log1p resolves deviding with 0 error
    df_split['log_ret'] = np.log1p(df_split['close'].pct_change())

    df_split['volume'] = np.log1p(df_split['volume'])

    df_split = df_split.dropna()

    features = [*FEATURE_COLUMNS, 'log_ret']

    scaler = RobustScaler()
    df_split[features] = scaler.fit_transform(df_split[features])
    df_split[features] = df_split[features].fillna(0)

    data = df_split[features].to_numpy()
    close_idx = features.index('close')

    x, y = [], []
    for i in range(len(data) - window_size - lag):
        x.append(data[i : i + window_size])

        current_close = data[i + window_size - 1, close_idx]
        future_close = data[i + window_size + lag - 1, close_idx]
        y.append(1 if future_close > current_close else 0)

    return torch.tensor(np.array(x), dtype=torch.float32), torch.tensor(
        np.array(y), dtype=torch.float32
    ).view(-1, 1)


def step_windowing(norm_result: dict[str, Any]) -> dict[str, Any]:
    _banner(4, f'Windowing (sizes {WINDOW_SIZES})')

    norm = norm_result['norm']
    datasets = build_datasets_for_all_windows(
        norm,
        target_col=TARGET_COLUMN,
        window_sizes=WINDOW_SIZES,
    )

    for ws, parts in datasets.items():
        print(f'\n  Window size = {ws}')
        for part_name, wd in parts.items():
            print(f'    {part_name:>5}: X {wd.x.shape}, y {wd.y.shape}')

    return {'datasets': datasets, **norm_result}


# -- Main ----------------------------------------------------------------------


def run_pipeline(source: Path = RAW_DATA_DIR, ticker: str = 'AAPL') -> dict[str, Any]:
    """Execute the full pipeline and return all artefacts."""
    df = step_load(source, ticker=ticker)
    step_visualize(df, ticker=ticker)
    norm_result = step_split_and_normalize(df)
    result = step_windowing(norm_result)

    print(f'\n{"=" * 60}')
    print('  Pipeline complete.')
    print(f'{"=" * 60}')
    return result


def run_pipeline_hybrid(
    source: Path = RAW_DATA_DIR,
    window_size: int = 10,
    lag: int = 1,
    test_size: float = 0.3,
    tickers: list[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Processes asset data into windowed training and testing tensors.

    Calculates log-returns, scales levels, and concatenates sequences.

    Args:
        source: Directory with 'sp500.csv'.
        window_size: Steps per input sequence.
        lag: Future step for labels.
        test_size: Ratio of test data.

    Returns:
        Tensors for (x_train, y_train, x_test, y_test).
    """
    all_x_train, all_y_train = [], []
    all_x_test, all_y_test = [], []

    full_df = pd.read_csv(source / 'sp500.csv')

    if tickers is None:
        tickers = full_df['Name'].unique()

    buffer = 20
    for ticker in tickers:
        df = full_df[full_df['Name'] == ticker].copy()
        df = df.sort_values('date')

        min_required = int((window_size + lag) / test_size) + buffer
        if len(df) < min_required:
            continue

        split = split_train_test(df, test_size=test_size)

        x_tr, y_tr = create_windowed_data_hybrid(split.train, window_size=window_size, lag=lag)
        x_ts, y_ts = create_windowed_data_hybrid(split.test, window_size=window_size, lag=lag)

        if x_tr.size(0) > 0:
            all_x_train.append(x_tr)
            all_y_train.append(y_tr)
            all_x_test.append(x_ts)
            all_y_test.append(y_ts)

    return (
        torch.cat(all_x_train, dim=0),
        torch.cat(all_y_train, dim=0),
        torch.cat(all_x_test, dim=0),
        torch.cat(all_y_test, dim=0),
    )


if __name__ == '__main__':
    run_pipeline()
