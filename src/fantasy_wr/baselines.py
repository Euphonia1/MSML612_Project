"""Naive history-based baselines computed from the unscaled input sequences."""

from __future__ import annotations

import numpy as np

from .config import FEATURES, TARGET

POINTS_IDX = FEATURES.index(TARGET)


def previous_season(X: np.ndarray, points_idx: int = POINTS_IDX) -> np.ndarray:
    return X[:, -1, points_idx]


def three_season_average(X: np.ndarray, points_idx: int = POINTS_IDX) -> np.ndarray:
    return X[:, :, points_idx].mean(axis=1)


BASELINES = {
    "Previous Season": previous_season,
    "3-Season Average": three_season_average,
}
