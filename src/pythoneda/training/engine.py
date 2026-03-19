import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, TensorDataset

from pythoneda.training.callbacks import EarlyStopping
from pythoneda.utils.helpers import calculate_accuracy


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    criterion: nn.modules.loss._Loss,
    device: torch.device | None,
) -> tuple[float, float]:
    """Trains the model for a single epoch.

    Args:
        model: The neural network model to train.
        dataloader: DataLoader providing the training batches.
        optimizer: Optimizer algorithm.
        criterion: Loss function.

    Returns:
        The average loss over all batches in the epoch.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    model.to(device)

    for b_x, b_y in dataloader:
        batch_x = b_x.to(device)
        batch_y = b_y.to(device)

        optimizer.zero_grad()
        outputs = model(batch_x)

        if outputs.shape != batch_y.shape:
            batch_y = batch_y.view_as(outputs)

        loss = criterion(outputs, batch_y.float())
        loss.backward()

        clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item()

        with torch.no_grad():
            probs = torch.sigmoid(outputs)
            decisionvalue = 0.5
            preds = probs.ge(decisionvalue).float()
            correct += int((preds == batch_y).sum().item())
            total += batch_y.size(0)

    avg_loss = running_loss / len(dataloader)
    accuracy = 100 * correct / total

    return avg_loss, accuracy


def evaluate_model(
    model: nn.Module,
    criterion: nn.modules.loss._Loss,
    test_data: tuple[torch.Tensor, torch.Tensor],
    device: torch.device | None,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """
    Evaluates the model on test data, calculating Loss and Accuracy.

    Args:
        model: Trained PyTorch model.
        criterion: Loss function.
        test_data: Tuple of (X_test, y_test) tensors.

    Returns:
        average_loss, accuracy_percentage
    """
    model.to(device)
    model.eval()
    x_test, y_test = test_data

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_test, y_test), batch_size=32
    )

    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    total_loss: float = 0.0

    with torch.no_grad():
        for bx, by in loader:
            batch_x = bx.to(device)
            batch_y = by.to(device)
            outputs = model(batch_x)

            loss = criterion(outputs, batch_y.view_as(outputs))
            total_loss += loss.item() * batch_x.size(0)

            all_logits.append(outputs.cpu())
            all_targets.append(batch_y.cpu())

    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)
    avg_loss = total_loss / len(targets)

    return avg_loss, torch.sigmoid(logits), targets


def train_model(
    model: nn.Module,
    config: tuple[torch.optim.Optimizer, nn.modules.loss._Loss],
    features: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device | None,
    epochs: int = 50,
) -> tuple[list[float], list[float]]:
    """
    Trains the model over multiple epochs and evaluates on test data.

    Args:
        model: The neural network model to train.
        config: Tuple containing the (optimizer, criterion).
        features: Tuple of (X_train, y_train, X_test, y_test) tensors.
        epochs: Number of training iterations.

    Returns:
        A tuple containing (list of training losses, list of testing losses).
    """
    optimizer, criterion = config
    x_train, y_train, x_test, y_test = features

    model.to(device)

    dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        TensorDataset(x_train, y_train),  # type: ignore[arg-type]
        batch_size=2048,
        shuffle=True,
    )

    train_losses = []
    test_losses = []

    early_stopper = EarlyStopping(patience=15)

    for epoch in range(epochs):
        train_loss, train_accuracy = train_one_epoch(
            model, dataloader, optimizer, criterion, device
        )

        test_loss, test_probs, test_targets = evaluate_model(
            model, criterion, (x_test, y_test), device
        )

        train_losses.append(train_loss)
        test_losses.append(test_loss)

        early_stopper(test_loss)

        if early_stopper.early_stop:
            print('-' * 30)
            print(f'Early stopping in epoch {epoch}')
            break
        if (epoch + 1) % 10 == 0:
            print(
                f'Epoch [{epoch + 1}/{epochs}], \n'
                f'Train Loss: {train_loss:.4f}, '
                f'Train Accuracy: {train_accuracy:.2f}%, \n'
                f'Val Loss: {test_loss:.4f}, '
                f'Val Accuracy: {calculate_accuracy(test_probs, test_targets):.2f}%'
            )

    return train_losses, test_losses
