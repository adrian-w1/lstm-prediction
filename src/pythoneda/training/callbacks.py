class EarlyStopping:
    """
    Early stops the training if validation loss doesn't improve after a given patience.

    Attributes:
        patience (int): How many epochs to wait after last time validation loss improved.
        min_delta (float): Minimum change in the monitored quantity to qualify as an improvement.
        counter (int): Current count of epochs without improvement.
        best_loss (Optional[float]): Best validation loss observed so far.
        early_stop (bool): Flag to indicate if training should be stopped.
    """

    def __init__(self, patience: int = 30, min_delta: float = 1e-4) -> None:
        self.patience: int = patience
        self.min_delta: float = min_delta
        self.counter: int = 0
        self.best_loss: float | None = None
        self.early_stop: bool = False

    def __call__(self, val_loss: float) -> None:
        """
        Check if the current validation loss is an improvement.

        Args:
            val_loss (float): Current validation loss to compare against the best observed.
        """
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
