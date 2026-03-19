from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

DEFAULT_DATE_COLUMN = 'date'
DEFAULT_PRICE_COLUMN = 'open'
DEFAULT_OUTPUT_DIR = Path('paper/figures')


def _ensure_output_dir(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _collect_csv_files(source: Path) -> list[Path]:
    if source.is_file():
        return [source]

    files = sorted(source.glob('*.csv'))
    if not files:
        message = f"No CSV files found in '{source}'."
        raise FileNotFoundError(message)
    return files


def load_data(
    source: str | Path,
    *,
    date_column: str = DEFAULT_DATE_COLUMN,
    ticker: str | None = None,
    subset_rows: float | None = None,
) -> pd.DataFrame:
    """Load one or many CSV files, keep chronological order, handle missing values.

    - Reads a single CSV or concatenates all CSVs in a directory.
    - Optionally filters to a single ticker (e.g. ``ticker="AAPL"``).
    - Keeps time ordering intact (no shuffling).
    - Optional subset to limit rows (int for absolute count, float for fraction).
    - Forward-fills missing values, then drops any remaining rows with NA.
    """
    path = Path(source)
    files = _collect_csv_files(path)

    frames = [pd.read_csv(file, parse_dates=[date_column]) for file in files]
    df = pd.concat(frames, ignore_index=True)

    if ticker is not None and 'Name' in df.columns:
        df = df[df['Name'] == ticker].reset_index(drop=True)

    # Optional downsampling for limited hardware
    if subset_rows is not None:
        fraction = float(subset_rows)
        if fraction <= 0:
            message = 'subset_rows must be positive.'
            raise ValueError(message)
        limit = max(1, int(len(df) * fraction)) if fraction <= 1 else min(len(df), int(fraction))
        df = df.iloc[:limit].copy()

    # Sort strictly by date (stable sort to keep intra-day order)
    df = df.sort_values(date_column, kind='mergesort', ignore_index=True)

    # Handle missing values: forward-fill, then drop remaining gaps
    return df.ffill().dropna()


def compute_returns(
    df: pd.DataFrame,
    *,
    price_column: str = DEFAULT_PRICE_COLUMN,
    return_column: str = 'return',
) -> pd.DataFrame:
    """Add simple percentage returns to the dataframe."""
    result = df.copy()
    result[return_column] = result[price_column].pct_change()
    return result


def plot_price_over_time(
    df: pd.DataFrame,
    *,
    date_column: str = DEFAULT_DATE_COLUMN,
    price_column: str = DEFAULT_PRICE_COLUMN,
    name_prefix: str = '',
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Plot price over time and save to disk."""
    output_dir = _ensure_output_dir(output_dir)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df[date_column], df[price_column], linewidth=1)
    ax.set_title(f'{price_column} over time')
    ax.set_xlabel('Date')
    ax.set_ylabel(price_column)
    ax.grid(visible=True, linestyle='--', alpha=0.5)

    output_path = output_dir / f'{name_prefix}_price_over_time.png'
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_return_distribution(
    df: pd.DataFrame,
    *,
    return_column: str = 'return',
    name_prefix: str = '',
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Plot histogram of returns."""
    output_dir = _ensure_output_dir(output_dir)
    fig, ax = plt.subplots(figsize=(6, 4))
    returns = df[return_column].dropna()
    ax.hist(returns, bins=50, alpha=0.8, edgecolor='black')
    ax.set_title('Return distribution')
    ax.set_xlabel(return_column)
    ax.set_ylabel('Frequency')
    ax.grid(visible=True, linestyle='--', alpha=0.5)

    output_path = output_dir / f'{name_prefix}_return_distribution.png'
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_train_test_split(  # noqa: PLR0913
    df: pd.DataFrame,
    *,
    date_column: str = DEFAULT_DATE_COLUMN,
    price_column: str = DEFAULT_PRICE_COLUMN,
    test_size: float = 0.2,
    name_prefix: str = '',
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Visualize chronological train/test split without shuffling."""
    if not 0 < test_size < 1:
        message = 'test_size must be in (0, 1).'
        raise ValueError(message)

    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    output_dir = _ensure_output_dir(output_dir)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_df[date_column], train_df[price_column], label='Train', linewidth=1)
    ax.plot(test_df[date_column], test_df[price_column], label='Test', linewidth=1)
    ax.axvline(
        train_df[date_column].iloc[-1],
        color='red',
        linestyle='--',
        label='Split',
    )
    ax.set_title('Train/Test split (chronological)')
    ax.set_xlabel('Date')
    ax.set_ylabel(price_column)
    ax.legend()
    ax.grid(visible=True, linestyle='--', alpha=0.5)

    output_path = output_dir / f'{name_prefix}_train_test_split.png'
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_price_with_moving_averages(  # noqa: PLR0913
    df: pd.DataFrame,
    *,
    date_column: str = DEFAULT_DATE_COLUMN,
    price_column: str = DEFAULT_PRICE_COLUMN,
    windows: tuple[int, ...] = (50, 200),
    name_prefix: str = '',
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Plot price with moving-average overlays."""
    output_dir = _ensure_output_dir(output_dir)
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(df[date_column], df[price_column], linewidth=0.8, alpha=0.7, label='Daily Open')
    colors = ['darkorange', 'crimson', 'seagreen']
    for win, color in zip(windows, colors, strict=False):
        ma = df[price_column].rolling(window=win).mean()
        ax.plot(df[date_column], ma, linewidth=1.4, color=color, label=f'{win}-day MA')

    ax.set_xlabel('Date', fontsize=11)
    ax.set_ylabel('Open price (USD)', fontsize=11)
    ax.legend(fontsize=10)
    ax.tick_params(labelsize=10)
    ax.grid(visible=True, linestyle='--', alpha=0.5)

    output_path = output_dir / f'{name_prefix}open_moving_avg.png'
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_train_test_boxplot(  # noqa: PLR0913
    df: pd.DataFrame,
    *,
    price_column: str = DEFAULT_PRICE_COLUMN,
    test_size: float = 0.2,
    val_size: float = 0.1,
    name_prefix: str = '',
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Side-by-side box plots comparing train vs. test price distributions."""
    output_dir = _ensure_output_dir(output_dir)

    n = len(df)
    n_test = int(n * test_size)
    n_val = int(n * val_size)
    n_train = n - n_test - n_val

    train_prices = df[price_column].iloc[:n_train]
    test_prices = df[price_column].iloc[n_train + n_val:]

    fig, ax = plt.subplots(figsize=(5, 4))
    bp = ax.boxplot(
        [train_prices, test_prices],
        tick_labels=['Train', 'Test'],
        patch_artist=True,
        widths=0.5,
        medianprops={'color': 'black', 'linewidth': 1.5},
    )
    bp['boxes'][0].set_facecolor('steelblue')
    bp['boxes'][0].set_alpha(0.7)
    bp['boxes'][1].set_facecolor('darkorange')
    bp['boxes'][1].set_alpha(0.7)

    ax.set_ylabel('Open price (USD)', fontsize=11)
    ax.tick_params(labelsize=10)
    ax.grid(visible=True, linestyle='--', alpha=0.5, axis='y')

    output_path = output_dir / f'{name_prefix}train_test_boxplot.png'
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_mutual_information(  # noqa: PLR0913
    df: pd.DataFrame,
    *,
    price_column: str = DEFAULT_PRICE_COLUMN,
    max_lag: int = 50,
    n_neighbors: int = 5,
    name_prefix: str = '',
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Plot Mutual Information between returns at lag τ for τ = 1 … max_lag."""
    output_dir = _ensure_output_dir(output_dir)

    returns = df[price_column].pct_change().dropna().to_numpy()

    lags = np.arange(1, max_lag + 1)
    mi_values = np.empty(len(lags))

    for idx, lag in enumerate(lags):
        x = returns[: len(returns) - lag].reshape(-1, 1)
        y = returns[lag:]
        mi_values[idx] = mutual_info_regression(
            x, y, n_neighbors=n_neighbors, random_state=42,
        )[0]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(lags, mi_values, marker='o', markersize=3, linewidth=1.2, color='steelblue')
    ax.axhline(0, color='grey', linewidth=0.8, linestyle='--')
    ax.set_xlabel(r'Lag $\tau$', fontsize=11)
    ax.set_ylabel('Mutual Information (nats)', fontsize=11)
    ax.tick_params(labelsize=10)
    ax.grid(visible=True, linestyle='--', alpha=0.5)

    output_path = output_dir / f'{name_prefix}mi_plot.png'
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def compose_loss_curve_grid(
    *,
    source_dir: Path,
    tickers: list[str],
    window_sizes: tuple[int, ...] = (10, 20, 50),
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    filename_template: str = 'lr_loss_curves_w{ws}.png',
) -> list[Path]:
    """Stitch per-ticker loss-curve PNGs into one grid figure per window size.

    Expects files at ``source_dir/{ticker}/{ticker}_w{ws}_loss_curves.png``.
    Produces one composite image per window size saved to *output_dir*.
    """
    output_dir = _ensure_output_dir(output_dir)
    saved: list[Path] = []

    n = len(tickers)
    ncols = min(n, 3)
    nrows = -(-n // ncols)  # ceiling division

    for ws in window_sizes:
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
        axes_flat = np.asarray(axes).ravel()

        for idx, ticker in enumerate(tickers):
            img_path = source_dir / ticker / f'{ticker}_w{ws}_loss_curves.png'
            img = plt.imread(str(img_path))
            axes_flat[idx].imshow(img)
            axes_flat[idx].set_title(ticker, fontsize=12, fontweight='bold')
            axes_flat[idx].axis('off')

        for idx in range(n, len(axes_flat)):
            axes_flat[idx].axis('off')

        fig.suptitle(f'LSTM Regressor – Loss Curves (window = {ws})', fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        out_path = output_dir / filename_template.format(ws=ws)
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        saved.append(out_path)

    return saved


def create_overview_plots(  # noqa: PLR0913
    df: pd.DataFrame,
    *,
    date_column: str = DEFAULT_DATE_COLUMN,
    price_column: str = DEFAULT_PRICE_COLUMN,
    test_size: float = 0.2,
    name_prefix: str = '',
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    """Create a small set of plots for the report."""
    df_with_returns = compute_returns(df, price_column=price_column)

    return {
        'price_over_time': plot_price_over_time(
            df_with_returns,
            date_column=date_column,
            price_column=price_column,
            name_prefix=name_prefix,
            output_dir=output_dir,
        ),
        'return_distribution': plot_return_distribution(
            df_with_returns,
            return_column='return',
            name_prefix=name_prefix,
            output_dir=output_dir,
        ),
        'train_test_split': plot_train_test_split(
            df_with_returns,
            date_column=date_column,
            price_column=price_column,
            test_size=test_size,
            name_prefix=name_prefix,
            output_dir=output_dir,
        ),
    }
