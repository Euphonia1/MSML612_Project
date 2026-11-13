"""Metrics and comparison tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

SCORING_BINS = [-np.inf, 50, 100, 150, 200, np.inf]
SCORING_LABELS = ["0–50", "50–100", "100–150", "150–200", "200+"]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation — how well a model orders players, which is what drafting needs."""
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "N": int(len(y_true)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "Bias": float(np.mean(err)),
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "Spearman": spearman(y_true, y_pred),
    }


def compare_models(y_true: np.ndarray, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = [{"Model": name, **regression_metrics(y_true, preds)} for name, preds in predictions.items()]
    return pd.DataFrame(rows).set_index("Model")


def compare_by_season(pred_df: pd.DataFrame, model_cols: list[str]) -> pd.DataFrame:
    """MAE per model per target season."""
    out = {
        year: {col: float(np.mean(np.abs(g[col] - g["Actual"]))) for col in model_cols}
        for year, g in pred_df.groupby("Year")
    }
    table = pd.DataFrame(out).T
    table.index.name = "Year"
    table.insert(0, "N", pred_df.groupby("Year").size())
    return table


def error_by_range(pred_df: pd.DataFrame, model_cols: list[str]) -> pd.DataFrame:
    """MAE per model, bucketed by the player's actual scoring tier."""
    df = pred_df.assign(
        Scoring_Range=pd.cut(pred_df["Actual"], bins=SCORING_BINS, labels=SCORING_LABELS)
    )
    grouped = df.groupby("Scoring_Range", observed=True)
    table = pd.DataFrame({"Players": grouped.size(), "Avg_Actual": grouped["Actual"].mean()})
    for col in model_cols:
        table[f"MAE_{col}"] = grouped.apply(
            lambda g, c=col: float(np.mean(np.abs(g[c] - g["Actual"]))), include_groups=False
        )
    return table
