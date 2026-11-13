"""Training loop with early stopping, plus inference helpers."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import TrainConfig


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    train_mae: list[float] = field(default_factory=list)
    val_mae: list[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(preference: str = "auto") -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _run_epoch(model, loader, criterion, device, optimizer=None) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = total_mae = 0.0
    n = 0
    with torch.set_grad_enabled(training):
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * X_batch.size(0)
            total_mae += torch.abs(preds - y_batch).sum().item()
            n += X_batch.size(0)
    return total_loss / n, total_mae / n


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
    device: torch.device,
    verbose: bool = True,
) -> History:
    """Train with MSE loss and AdamW; restore the weights with the best validation loss."""
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    history = History()
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0

    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_mae = _run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_mae = _run_epoch(model, val_loader, criterion, device)

        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        history.train_mae.append(train_mae)
        history.val_mae.append(val_mae)

        if verbose:
            print(
                f"Epoch {epoch:3d}/{cfg.epochs} | "
                f"Train MSE {train_loss:8.2f}  MAE {train_mae:6.2f} | "
                f"Val MSE {val_loss:8.2f}  MAE {val_mae:6.2f}"
            )

        if val_loss < history.best_val_loss:
            history.best_val_loss = val_loss
            history.best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg.patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch} (best epoch {history.best_epoch}).")
                break

    model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds = [model(X_batch.to(device)).cpu().numpy().ravel() for X_batch, _ in loader]
    return np.concatenate(preds) if preds else np.array([], dtype=np.float32)
