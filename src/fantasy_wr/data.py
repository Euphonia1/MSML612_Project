"""Loading the historical stats and turning them into 3-season sequences."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .config import FEATURES, POSITION, SEQ_LEN, STATS_CSV, TARGET, SplitConfig


@dataclass
class SequenceData:
    """Model inputs ``X`` (n, seq_len, n_features), targets ``y`` (n,) and per-row metadata."""

    X: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, mask: np.ndarray) -> "SequenceData":
        mask = np.asarray(mask, dtype=bool)
        return SequenceData(self.X[mask], self.y[mask], self.meta[mask].reset_index(drop=True))


def load_stats(path: Path | str = STATS_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def build_sequences(
    stats_df: pd.DataFrame,
    features: list[str] = FEATURES,
    target: str = TARGET,
    position: str = POSITION,
    seq_len: int = SEQ_LEN,
    year_range: tuple[int, int] = (SplitConfig.min_year, SplitConfig.max_year),
) -> SequenceData:
    """Sliding window over each player's career.

    Each example uses ``seq_len`` consecutive seasons as input and the season
    immediately after as the target. Windows containing a gap year are skipped.
    """
    df = stats_df[
        (stats_df["Pos"] == position) & stats_df["Year"].between(*year_range)
    ].sort_values(["Key", "Year"])

    X, y, meta = [], [], []
    for key, player in df.groupby("Key", sort=True):
        years = player["Year"].to_numpy()
        feats = player[features].to_numpy(dtype=np.float32)
        targets = player[target].to_numpy(dtype=np.float32)
        names = player["Player"].to_numpy()
        teams = player["Tm"].to_numpy() if "Tm" in player else [None] * len(player)

        for i in range(seq_len, len(player)):
            if not np.all(np.diff(years[i - seq_len : i + 1]) == 1):
                continue
            X.append(feats[i - seq_len : i])
            y.append(targets[i])
            meta.append({"Key": key, "Player": names[i], "Team": teams[i], "Year": int(years[i])})

    n_feat = len(features)
    return SequenceData(
        X=np.asarray(X, dtype=np.float32).reshape(-1, seq_len, n_feat),
        y=np.asarray(y, dtype=np.float32),
        meta=pd.DataFrame(meta, columns=["Key", "Player", "Team", "Year"]),
    )


def split_by_year(data: SequenceData, splits: SplitConfig = SplitConfig()) -> dict[str, SequenceData]:
    years = data.meta["Year"].to_numpy()
    return {
        name: data.subset((years >= lo) & (years <= hi))
        for name, (lo, hi) in [("train", splits.train), ("val", splits.val), ("test", splits.test)]
    }


class SequenceScaler:
    """StandardScaler applied per-feature across all timesteps; fit on training data only."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()

    def fit(self, X: np.ndarray) -> "SequenceScaler":
        self.scaler.fit(X.reshape(-1, X.shape[-1]))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.scaler.mean_, "scale": self.scaler.scale_}


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32).unsqueeze(1),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
