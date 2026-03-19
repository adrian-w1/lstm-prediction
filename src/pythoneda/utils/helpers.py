from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import MaxNLocator
from scipy.stats import entropy
from torch import nn


def visualization(
    train_losses: list[float],
    test_losses: list[float],
    output_dir: Path,
    filename: str = 'loss_curves.png',
) -> None:
    """
    Plots training and test loss curves and saves the plot to a file.
    """
    grid_flag = True
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training')
    plt.plot(test_losses, label='Test')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (BCEWithLogits)')
    plt.legend()
    plt.grid(grid_flag)

    file_path = output_dir / filename
    plt.savefig(file_path)
    print(f'Plot saved to: {file_path}')

    plt.close()


def print_baseline_report(y_test: torch.Tensor, certain_acc: float) -> None:
    """Compares model accuracy against the 'always up' baseline."""
    n_up = int(y_test.eq(1.0).sum().item())
    baseline_acc = calculate_accuracy(torch.ones_like(y_test), y_test)

    print('-' * 30)
    print('Baseline Check')
    print('-' * 30)
    print(f"Baseline ('Always Up'): {n_up}/{y_test.size(0)} ({baseline_acc:.2f}%)")
    print(f'Model Accuracy (Certain): {certain_acc:.2f}%')

    if certain_acc == 0:
        print('>>> NO SIGNAL: Model was not confident enough to trade.')
    elif certain_acc > baseline_acc:
        diff = certain_acc - baseline_acc
        print(f'>>> SUCCESS: Confident signals beat the baseline by {diff:.2f}%!')
    else:
        print(">>> FAIL: Even when confident, Model is worse than guessing 'up' every time.")
    print('-' * 30)


def save_model(model: nn.Module, optimizer: torch.optim.Optimizer, path: Path) -> None:
    """
    Saves the model state dict and optimizer state dict to a file.

    Args:
        model: The trained PyTorch model.
        optimizer: The optimizer used during training.
        path: The path where the model should be saved (e.g., Path('model.pth')).
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        },
        path,
    )

    print(f'Model and optimizer saved to: {path}')


def print_confidence_report(
    probs: torch.Tensor, targets: torch.Tensor, margin: float = 0.1, cutoff: float = 0.5
) -> float:
    """Prints a one-line summary of confident vs. total predictions using Torch operators."""
    # AI wrote this function
    preds = probs.ge(cutoff).float()
    targets = targets.view_as(preds)

    lower = cutoff - margin
    upper = cutoff + margin

    is_certain = probs.le(lower).logical_or(probs.ge(upper))

    n_certain = int(is_certain.sum().item())
    total = targets.size(0)

    acc_all = calculate_accuracy(probs, targets)

    acc_conf = 0.0
    if n_certain > 0:
        acc_conf = calculate_accuracy(probs[is_certain], targets[is_certain])
    print('-' * 30)
    print('Confidence Report')
    print('-' * 30)
    print(f'Certain: {n_certain}/{total} ({n_certain / total:.1%})')
    print(f'Acc (Certain): {acc_conf:.2f}%')
    print(f'Acc (All): {acc_all:.2f}%')
    return acc_conf


def calculate_accuracy(probs: torch.Tensor, targets: torch.Tensor) -> float:
    """Calculates accuracy from probabilities and targets."""
    preds = probs.ge(0.5).float()
    return float(preds.eq(targets.view_as(preds)).float().mean().item()) * 100


def mutual_information_empirical(
    x: np.ndarray[Any, Any], y: np.ndarray[Any, Any], bins: int = 30
) -> float:
    """
    Computes the Mutual Information I(X;Y) = H(X) + H(Y) - H(X,Y).
    """
    h_x = calculate_empirical_entropy(x, bins)
    h_y = calculate_empirical_entropy(y, bins)
    h_xy = calculate_joint_entropy(x, y, bins)

    return h_x + h_y - h_xy


def calculate_empirical_entropy(data: np.ndarray[Any, Any] | pd.Series, bins: int = 30) -> float:
    """
    Calculates the Shannon entropy H(X) using histogram-based binning.

    Args:
        data: The input array or series to analyze.
        bins: Number of bins for the histogram discretization.

    Returns:
        The empirical entropy in bits.
    """
    p, _ = np.histogram(data, bins=bins, density=True)
    p = p[p > 0]
    p /= p.sum()
    return float(entropy(p, base=2))


def calculate_joint_entropy(
    x: np.ndarray[Any, Any], y: np.ndarray[Any, Any], bins: int = 30
) -> float:
    """
    Calculates the joint entropy H(X,Y) using a 2D histogram.
    """
    p_xy, _, _ = np.histogram2d(x, y, bins=bins, density=True)
    p_xy = p_xy[p_xy > 0]
    p_xy /= p_xy.sum()
    return float(entropy(p_xy, base=2))


def plot_mi_analysis(
    df: pd.DataFrame,
    ticker: str,
    target_col: str = 'close',
    window_size: int = 50,
    *,
    use_log_returns: bool = True,
) -> None:
    df = df.copy().sort_values('date')

    df['date'] = pd.to_datetime(df['date'])

    if use_log_returns:
        data = np.log1p(df[target_col].pct_change()).dropna()
        label = 'Log Returns'
    else:
        data = df[target_col]
        label = 'Stock Prices'

    mi_values: list[float] = []
    dates: list[pd.Timestamp] = []

    for i in range(window_size, len(data) - 1):
        x = data.iloc[i - window_size : i].to_numpy()
        y = data.iloc[i - window_size + 1 : i + 1].to_numpy()

        mi = mutual_information_empirical(x, y, bins=20)
        mi_values.append(mi)
        dates.append(df['date'].iloc[i])

    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.set_title(f'Mutual Information Analysis: {ticker} ({label})')

    ax1.plot(dates, mi_values, color='blue', label='MI (bits)', alpha=0.7)
    ax1.set_ylabel('MI (bits)', color='blue')

    ax2 = ax1.twinx()
    ax2.plot(dates, data.iloc[-len(mi_values) :].values, color='gray', alpha=0.3)
    ax2.set_ylabel(label, color='gray')

    ax1.xaxis_date()
    ax1.xaxis.set_major_locator(MaxNLocator(nbins=10))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))  # type: ignore[no-untyped-call]

    fig.autofmt_xdate()
    plt.tight_layout()

    fig_dir = Path(__file__).resolve().parent.parent.parent.parent / 'paper' / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    filename = f'MI_{ticker}_{label.replace(" ", "_")}.png'
    plt.savefig(fig_dir / filename)
    plt.close()
