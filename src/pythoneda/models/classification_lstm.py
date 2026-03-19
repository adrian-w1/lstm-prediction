import torch
from torch import nn


class StockLSTM(nn.Module):
    """
    LSTM-based Neural Network for Binary Stock Trend Classification.
    Predicts whether the stock price will rise (1) or fall (0).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        output_dim: int = 1,
        dropout_rate: float = 0.0,
    ) -> None:
        """
        Args:
            input_dim: Number of features per time step.
            hidden_dim: Number of hidden units in the LSTM layer.
            num_layers: Number of stacked LSTM layers.
            output_dim: Dimension of the output (1 for binary classification).
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0,
        )

        self.dropout = nn.Dropout(dropout_rate)
        self.classification_head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_dim).

        Returns:
            logits (raw scores) of shape (batch_size, 1).
        """
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)

        out: torch.Tensor
        out, _ = self.lstm(x, (h0, c0))
        out = self.dropout(out[:, -1, :])

        logits: torch.Tensor = self.classification_head(out)

        return logits
