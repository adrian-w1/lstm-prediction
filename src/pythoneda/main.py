from pathlib import Path

import torch
from torch import nn

from pythoneda.data_pipeline.pipeline import run_pipeline_hybrid
from pythoneda.models.classification_lstm import StockLSTM
from pythoneda.training.engine import evaluate_model, train_model
from pythoneda.utils.helpers import (
    print_baseline_report,
    print_confidence_report,
    save_model,
    visualization,
)


def main() -> None:
    config: dict[str, int | float] = {
        'hidden_dim': 64,
        'num_layers': 2,
        'dropout': 0.3,
        'lr': 0.005,
        'weight_decay': 1e-5,
        'epochs': 2048,
    }
    tickers = ['AAPL', 'MSFT', 'ORCL', 'ADBE', 'NVDIA']

    x_train, y_train, x_test, y_test = run_pipeline_hybrid(tickers=tickers)

    model = StockLSTM(
        input_dim=x_train.shape[2],
        hidden_dim=int(config['hidden_dim']),
        num_layers=int(config['num_layers']),
        dropout_rate=config['dropout'],
    )
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    """
    device = torch.device('cpu')
    print('-' * 30)
    print(f'Code runs on {device}')
    print('-' * 30)
    model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config['lr'], weight_decay=config['weight_decay']
    )

    criterion = nn.BCEWithLogitsLoss()

    print('Starting training...')
    print('-' * 30)
    train_losses, test_losses = train_model(
        model,
        (optimizer, criterion),
        (x_train, y_train, x_test, y_test),
        device,
        epochs=int(config['epochs']),
    )

    print('-' * 30)
    print('Evaluating model...')

    final_loss, final_probs, final_targets = evaluate_model(
        model, criterion, (x_test, y_test), device
    )

    print('-' * 30)
    print(f'Final Train Loss: {train_losses[-1]:.4f}')
    print(f'Final Test Loss: {final_loss:.4f}')

    print_baseline_report(y_test, print_confidence_report(final_probs, final_targets))

    visualization(
        train_losses,
        test_losses,
        Path(__file__).resolve().parent.parent.parent / 'paper' / 'figures',
    )

    save_model(
        model,
        optimizer,
        Path(__file__).resolve().parent.parent.parent / 'saved_models' / 'cl_model.pth',
    )


if __name__ == '__main__':
    main()
