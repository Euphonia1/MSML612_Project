"""Training: target transforms, LR schedule, early stopping, and fitted-model wrapper."""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .baselines import previous_season
from .config import FEATURES, POSITIONS, TrainConfig
from .data import SequenceData, SequenceScaler, make_loader
from .model import FantasyTransformer

TARGET_MODES = ("raw", "standardized", "residual")


# --------------------------------------------------------------------------- utils
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(preference: str = "auto") -> torch.device:
    """CUDA if available, else CPU.

    MPS is not chosen automatically: for a model and batch this small it is ~3x slower
    than CPU on Apple Silicon. Pass ``"mps"`` explicitly to use it anyway.
    """
    if preference != "auto":
        return torch.device(preference)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- target
@dataclass
class TargetTransform:
    """Maps points <-> the model's training target, with statistics per target position.

    ``residual`` mode learns the change from last season, so the model only has to
    learn the adjustment on top of the previous-season baseline and is not pulled
    toward the population mean for elite players. Standardizing per position keeps
    one position's scale (e.g. RBs' larger swings) from dominating the loss.
    """

    mode: str = "residual"
    mean: dict[int, float] = field(default_factory=dict)
    std: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in TARGET_MODES:
            raise ValueError(f"target_mode must be one of {TARGET_MODES}, got {self.mode!r}")

    def _base(self, part: SequenceData) -> np.ndarray | float:
        return previous_season(part.X) if self.mode == "residual" else 0.0

    def fit(self, part: SequenceData) -> "TargetTransform":
        r = part.y - self._base(part)
        tpos = part.target_pos
        for p in np.unique(tpos):
            if self.mode == "raw":
                self.mean[int(p)], self.std[int(p)] = 0.0, 1.0
            else:
                self.mean[int(p)], self.std[int(p)] = float(r[tpos == p].mean()), float(r[tpos == p].std())
        return self

    def _lookup(self, part: SequenceData) -> tuple[np.ndarray, np.ndarray]:
        tpos = part.target_pos
        missing = set(np.unique(tpos).tolist()) - set(self.mean)
        if missing:
            raise ValueError(f"TargetTransform was not fit on position id(s) {sorted(missing)}")
        return (
            np.array([self.mean[p] for p in tpos], dtype=np.float64),
            np.array([self.std[p] for p in tpos], dtype=np.float64),
        )

    def scale(self, part: SequenceData) -> np.ndarray:
        """Per-example factor converting target units to points."""
        return self._lookup(part)[1]

    def transform(self, part: SequenceData) -> np.ndarray:
        mean, std = self._lookup(part)
        return ((part.y - self._base(part) - mean) / std).astype(np.float32)

    def inverse(self, part: SequenceData, z: np.ndarray) -> np.ndarray:
        mean, std = self._lookup(part)
        return z * std + mean + self._base(part)

    def state_dict(self) -> dict:
        return {
            "mode": self.mode,
            "mean": {POSITIONS[p]: v for p, v in self.mean.items()},
            "std": {POSITIONS[p]: v for p, v in self.std.items()},
        }


# --------------------------------------------------------------------------- loop
@dataclass
class History:
    """Per-epoch metrics. MSE/MAE are in fantasy points; loss is the training objective."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    train_mse: list[float] = field(default_factory=list)
    val_mse: list[float] = field(default_factory=list)
    train_mae: list[float] = field(default_factory=list)
    val_mae: list[float] = field(default_factory=list)
    lr: list[float] = field(default_factory=list)
    best_epoch: int = 0
    best_score: float = float("inf")


def warmup_cosine(warmup: int, total: int, min_ratio: float):
    """LR multiplier per epoch: linear warmup, then cosine decay to ``min_ratio``."""

    def fn(epoch: int) -> float:
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, total - warmup)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return fn


def make_criterion(cfg: TrainConfig) -> nn.Module:
    if cfg.loss == "huber":
        return nn.HuberLoss(delta=cfg.huber_delta)
    if cfg.loss == "mse":
        return nn.MSELoss()
    raise ValueError(f"loss must be 'huber' or 'mse', got {cfg.loss!r}")


def _run_epoch(model, loader, criterion, device, optimizer=None, grad_clip=None):
    """Returns (objective, mse, mae) averaged over samples; mse/mae are in points."""
    training = optimizer is not None
    model.train(training)
    total_loss = total_se = total_ae = 0.0
    n = 0
    with torch.set_grad_enabled(training):
        for X_batch, pos_batch, y_batch, scale_batch in loader:
            X_batch, pos_batch = X_batch.to(device), pos_batch.to(device)
            y_batch, scale_batch = y_batch.to(device), scale_batch.to(device)
            preds = model(X_batch, pos_batch)
            loss = criterion(preds, y_batch)
            if training:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            err = (preds - y_batch).detach() * scale_batch
            total_loss += loss.item() * X_batch.size(0)
            total_se += (err**2).sum().item()
            total_ae += err.abs().sum().item()
            n += X_batch.size(0)
    return total_loss / n, total_se / n, total_ae / n


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    cfg: TrainConfig,
    device: torch.device,
    max_epochs: int | None = None,
    verbose: bool = True,
) -> History:
    """Train with warmup+cosine AdamW and gradient clipping.

    With a ``val_loader``, early-stops on validation ``cfg.early_stop_metric`` (in points)
    and restores the best weights. Without one, trains for exactly ``max_epochs``.
    """
    criterion = make_criterion(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(cfg.warmup_epochs, cfg.epochs, cfg.min_lr_ratio)
    )
    n_epochs = max_epochs or cfg.epochs

    history = History()
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0

    for epoch in range(1, n_epochs + 1):
        history.lr.append(optimizer.param_groups[0]["lr"])
        loss, mse, mae = _run_epoch(model, train_loader, criterion, device, optimizer, cfg.grad_clip)
        history.train_loss.append(loss)
        history.train_mse.append(mse)
        history.train_mae.append(mae)
        scheduler.step()

        msg = f"Epoch {epoch:3d}/{n_epochs} | Train MAE {history.train_mae[-1]:6.2f}"
        if val_loader is not None:
            loss, mse, mae = _run_epoch(model, val_loader, criterion, device)
            history.val_loss.append(loss)
            history.val_mse.append(mse)
            history.val_mae.append(mae)
            msg += f" | Val MAE {history.val_mae[-1]:6.2f}  RMSE {math.sqrt(history.val_mse[-1]):6.2f}"

            score = history.val_mae[-1] if cfg.early_stop_metric == "mae" else history.val_mse[-1]
            if score < history.best_score:
                history.best_score = score
                history.best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
        if verbose:
            print(msg)
        if val_loader is not None and patience_counter >= cfg.patience:
            if verbose:
                print(f"Early stopping at epoch {epoch} (best epoch {history.best_epoch}).")
            break

    if val_loader is not None:
        model.load_state_dict(best_state)
    else:
        history.best_epoch = n_epochs
    return history


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds = [
        model(X_batch.to(device), pos_batch.to(device)).cpu().numpy().ravel()
        for X_batch, pos_batch, *_ in loader
    ]
    return np.concatenate(preds) if preds else np.array([], dtype=np.float32)


# --------------------------------------------------------------------------- fitted model
def build_model(cfg: TrainConfig, input_dim: int = len(FEATURES)) -> FantasyTransformer:
    return FantasyTransformer(
        input_dim=input_dim,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
        n_positions=len(POSITIONS),
    )


@dataclass
class FittedModel:
    """A trained network together with the input scaler and target transform it was trained with."""

    model: nn.Module
    scaler: SequenceScaler
    target: TargetTransform
    history: History
    device: torch.device
    seed: int

    def predict(self, part: SequenceData, batch_size: int = 256) -> np.ndarray:
        loader = make_loader(self.scaler.transform(part.X), part.pos, np.zeros(len(part)), batch_size, shuffle=False)
        return self.target.inverse(part, predict(self.model, loader, self.device))

    def state_dict(self) -> dict:
        return {
            "seed": self.seed,
            "model_state": {k: v.cpu() for k, v in self.model.state_dict().items()},
            "scaler": {k: v.tolist() for k, v in self.scaler.state_dict().items()},
            "target": self.target.state_dict(),
            "best_epoch": self.history.best_epoch,
        }


def fit_transformer(
    train: SequenceData,
    val: SequenceData | None,
    cfg: TrainConfig,
    seed: int,
    device: torch.device,
    max_epochs: int | None = None,
    verbose: bool = False,
) -> FittedModel:
    """Fit scaler + target transform on ``train`` and train one model with the given seed."""
    set_seed(seed)
    scaler = SequenceScaler().fit(train.X)
    target = TargetTransform(cfg.target_mode).fit(train)

    def loader(part: SequenceData, shuffle: bool, batch_size: int) -> DataLoader:
        return make_loader(
            scaler.transform(part.X), part.pos, target.transform(part), batch_size,
            shuffle=shuffle, seed=seed if shuffle else None, scale=target.scale(part),
        )

    train_loader = loader(train, shuffle=True, batch_size=cfg.batch_size)
    val_loader = loader(val, shuffle=False, batch_size=256) if val is not None else None

    model = build_model(cfg).to(device)
    history = train_model(model, train_loader, val_loader, cfg, device, max_epochs=max_epochs, verbose=verbose)
    return FittedModel(model, scaler, target, history, device, seed)
