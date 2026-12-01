"""Static figures saved to the output directory. """

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .train import History  # noqa: E402

# Categorical slots (identity follows the model, never its rank). MODEL_ORDER is the
# plotting order; it was checked with the dataviz palette validator (adjacent pairs pass
# the colour-vision-deficiency and normal-vision separation checks).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MODEL_COLORS = {
    "Transformer": SERIES[0],
    "FantasyPros": SERIES[1],
    "3-Season Average": SERIES[2],
    "Previous Season": SERIES[3],
}
MODEL_ORDER = ["Transformer", "FantasyPros", "3-Season Average", "Previous Season"]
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


def plot_learning_curves(histories: list[History], path: Path) -> None:
    """Validation-set MSE and MAE (in points) for every ensemble member, side by side.

    Separate panels rather than a dual-axis chart. Each seed is a thin line; the dotted
    line marks the median best epoch.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    best = float(np.median([h.best_epoch for h in histories]))
    alpha = 1.0 if len(histories) == 1 else 0.45
    for ax, (train_key, val_key, label) in zip(
        axes,
        [
            ("train_mse", "val_mse", "Mean squared error (points²)"),
            ("train_mae", "val_mae", "Mean absolute error (points)"),
        ],
    ):
        for i, h in enumerate(histories):
            epochs = np.arange(1, len(h.train_mae) + 1)
            ax.plot(epochs, getattr(h, train_key), color=SERIES[0], alpha=alpha, linewidth=1.5,
                    label="Training" if i == 0 else None)
            ax.plot(epochs, getattr(h, val_key), color=SERIES[1], alpha=alpha, linewidth=1.5,
                    label="Validation" if i == 0 else None)
        ax.axvline(best, color=INK_MUTED, linestyle=":", linewidth=1)
        ax.set_xlabel("Epoch")
        ax.set_title(label, loc="left")
        ax.legend()
    axes[1].annotate(
        f"median best epoch {best:g}",
        xy=(best, axes[1].get_ylim()[1]),
        xytext=(4, -12), textcoords="offset points", fontsize=9, color=INK_MUTED,
    )
    n = len(histories)
    fig.suptitle(
        f"Transformer learning curves ({n} seed{'s' if n > 1 else ''})", x=0.01, ha="left", color=INK, fontsize=13
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_actual_vs_predicted(
    pred_df: pd.DataFrame, positions: list[str], model_cols: list[str], path: Path, title: str
) -> None:
    """Small multiples: one row per position, one column per model, shared axes per row."""
    n_rows, n_cols = len(positions), len(model_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.3 * n_cols, 4.0 * n_rows), squeeze=False)
    for r, position in enumerate(positions):
        sub = pred_df[pred_df["Pos"] == position]
        lim = (0, float(np.nanmax(sub[["Actual", *model_cols]].to_numpy())) * 1.05)
        for c, col in enumerate(model_cols):
            ax = axes[r, c]
            mae = float(np.mean(np.abs(sub[col] - sub["Actual"])))
            ax.plot(lim, lim, color=INK_MUTED, linestyle="--", linewidth=1, label="Perfect prediction")
            ax.scatter(
                sub["Actual"], sub[col], s=18, alpha=0.65,
                color=_color(col, c), edgecolors=SURFACE, linewidths=0.5,
            )
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.set_title(f"{position} · {col}  (MAE {mae:.1f})", loc="left", fontsize=11)
            if r == n_rows - 1:
                ax.set_xlabel("Actual half-PPR points")
            if c == 0:
                ax.set_ylabel("Predicted half-PPR points")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_mae_by_range(range_df: pd.DataFrame, positions: list[str], model_cols: list[str], path: Path, title: str) -> None:
    """Grouped bars of MAE per scoring tier; one panel per position (index level 0 of ``range_df``)."""
    model_cols = [m for m in MODEL_ORDER if m in model_cols] + [m for m in model_cols if m not in MODEL_ORDER]
    fig, axes = plt.subplots(len(positions), 1, figsize=(10, 3.6 * len(positions)), squeeze=False)
    ymax = float(range_df[[f"MAE_{c}" for c in model_cols]].to_numpy().max()) * 1.25
    width = 0.8 / len(model_cols)
    for ax, position in zip(axes[:, 0], positions):
        tbl = range_df.loc[position]
        x = np.arange(len(tbl))
        for i, col in enumerate(model_cols):
            ax.bar(
                x + (i - (len(model_cols) - 1) / 2) * width,
                tbl[f"MAE_{col}"], width=width * 0.92,
                color=_color(col, i), label=col,
            )
        ax.set_xticks(x, [f"{r}\n(n={n})" for r, n in zip(tbl.index, tbl["Players"])])
        ax.set_ylabel("MAE (points)")
        ax.set_ylim(0, ymax)
        ax.grid(axis="x", visible=False)
        ax.set_title(position, loc="left")
    axes[-1, 0].set_xlabel("Actual half-PPR points")
    axes[0, 0].legend(ncols=len(model_cols), loc="upper left", fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
