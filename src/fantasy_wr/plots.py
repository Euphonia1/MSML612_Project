"""Static figures saved to the output directory."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .train import History  # noqa: E402

# Categorical slots in fixed order (identity follows the series, never its rank)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MODEL_COLORS = {
    "Transformer": SERIES[0],
    "FantasyPros": SERIES[1],
    "3-Season Average": SERIES[2],
    "Previous Season": SERIES[3],
}
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_MUTED,
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "legend.frameon": False,
    "lines.linewidth": 2,
})


def _color(model: str, i: int) -> str:
    return MODEL_COLORS.get(model, SERIES[i % len(SERIES)])


def plot_learning_curves(history: History, path: Path) -> None:
    """MSE and MAE side by side (separate axes, not a dual-axis chart)."""
    epochs = np.arange(1, len(history.train_loss) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (train, val, label) in zip(
        axes,
        [
            (history.train_loss, history.val_loss, "Mean squared error"),
            (history.train_mae, history.val_mae, "Mean absolute error (points)"),
        ],
    ):
        ax.plot(epochs, train, color=SERIES[0], label="Training")
        ax.plot(epochs, val, color=SERIES[1], label="Validation")
        ax.axvline(history.best_epoch, color=INK_MUTED, linestyle=":", linewidth=1)
        ax.set_xlabel("Epoch")
        ax.set_title(label, loc="left")
        ax.legend()
    axes[0].annotate(
        f"best epoch {history.best_epoch}",
        xy=(history.best_epoch, axes[0].get_ylim()[1]),
        xytext=(4, -12), textcoords="offset points", fontsize=9, color=INK_MUTED,
    )
    fig.suptitle("Transformer learning curves", x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_actual_vs_predicted(pred_df: pd.DataFrame, model_cols: list[str], path: Path, title: str) -> None:
    """Small multiples: one scatter per model on shared axes."""
    lim = (0, float(np.nanmax(pred_df[["Actual", *model_cols]].to_numpy())) * 1.05)
    fig, axes = plt.subplots(1, len(model_cols), figsize=(5 * len(model_cols), 4.8), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for i, (ax, col) in enumerate(zip(axes, model_cols)):
        mae = float(np.mean(np.abs(pred_df[col] - pred_df["Actual"])))
        ax.plot(lim, lim, color=INK_MUTED, linestyle="--", linewidth=1, label="Perfect prediction")
        ax.scatter(
            pred_df["Actual"], pred_df[col], s=22, alpha=0.65,
            color=_color(col, i), edgecolors=SURFACE, linewidths=0.5,
        )
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_title(f"{col}  (MAE {mae:.1f})", loc="left")
        ax.set_xlabel("Actual half-PPR points")
    axes[0].set_ylabel("Predicted half-PPR points")
    axes[0].legend(loc="upper left")
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_mae_by_range(range_df: pd.DataFrame, model_cols: list[str], path: Path, title: str) -> None:
    """Grouped bars of MAE per scoring tier."""
    x = np.arange(len(range_df))
    width = 0.8 / len(model_cols)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, col in enumerate(model_cols):
        ax.bar(
            x + (i - (len(model_cols) - 1) / 2) * width,
            range_df[f"MAE_{col}"], width=width * 0.92,
            color=_color(col, i), label=col,
        )
    ax.set_xticks(x, [f"{r}\n(n={n})" for r, n in zip(range_df.index, range_df["Players"])])
    ax.set_xlabel("Actual half-PPR points")
    ax.set_ylabel("Mean absolute error (points)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, float(range_df[[f"MAE_{c}" for c in model_cols]].to_numpy().max()) * 1.2)
    ax.legend(ncols=len(model_cols), loc="upper left")
    ax.set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
