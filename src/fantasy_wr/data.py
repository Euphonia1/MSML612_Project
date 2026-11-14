"""Loading the historical stats and turning them into 3-season sequences."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .config import FEATURES, POSITION_IDS, POSITIONS, SEQ_LEN, STATS_CSV, TARGET, SplitConfig


@dataclass
class SequenceData:
    """One example per (player, target season).

    X:    (n, seq_len, n_features) stats for the input seasons
    pos:  (n, seq_len) position id of each input season (see ``config.POSITION_IDS``)
    y:    (n,) half-PPR points in the target season
    meta: Key, Player, Team, Year, Pos (Pos = position in the target season)
    """

    X: np.ndarray
    pos: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame

    def __len__(self) -> int:
        return len(self.y)

    @property
    def target_pos(self) -> np.ndarray:
        """Position id of each example's target season."""
        return self.meta["Pos"].map(POSITION_IDS).to_numpy(dtype=np.int64)

    def subset(self, mask: np.ndarray) -> "SequenceData":
        mask = np.asarray(mask, dtype=bool)
        return SequenceData(self.X[mask], self.pos[mask], self.y[mask], self.meta[mask].reset_index(drop=True))

    def for_position(self, position: str) -> "SequenceData":
        return self.subset(self.meta["Pos"].to_numpy() == position)

    @staticmethod
    def concat(*parts: "SequenceData") -> "SequenceData":
        return SequenceData(
            X=np.concatenate([p.X for p in parts]),
            pos=np.concatenate([p.pos for p in parts]),
            y=np.concatenate([p.y for p in parts]),
            meta=pd.concat([p.meta for p in parts], ignore_index=True),
        )


def load_stats(path: Path | str = STATS_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def build_sequences(
    stats_df: pd.DataFrame,
    features: list[str] = FEATURES,
    target: str = TARGET,
    positions: tuple[str, ...] = POSITIONS,
    seq_len: int = SEQ_LEN,
    year_range: tuple[int, int] = (SplitConfig.min_year, SplitConfig.max_year),
) -> SequenceData:
    """Sliding window over each player's career.

    Each example uses ``seq_len`` consecutive seasons as input and the season immediately
    after as the target. Seasons at any of ``positions`` count toward a window, so a WR
    who spent one year listed at RB keeps a contiguous history. Windows with a gap year
    (or a season at an excluded position, e.g. QB) are skipped.
    """
    df = stats_df[
        stats_df["Pos"].isin(positions) & stats_df["Year"].between(*year_range)
    ].sort_values(["Key", "Year"])

    X, pos, y, meta = [], [], [], []
    for key, player in df.groupby("Key", sort=True):
        years = player["Year"].to_numpy()
        feats = player[features].to_numpy(dtype=np.float32)
        pos_ids = player["Pos"].map(POSITION_IDS).to_numpy(dtype=np.int64)
        targets = player[target].to_numpy(dtype=np.float32)
        names = player["Player"].to_numpy()
        teams = player["Tm"].to_numpy() if "Tm" in player else [None] * len(player)
        season_pos = player["Pos"].to_numpy()

        for i in range(seq_len, len(player)):
            if not np.all(np.diff(years[i - seq_len : i + 1]) == 1):
                continue
            X.append(feats[i - seq_len : i])
            pos.append(pos_ids[i - seq_len : i])
            y.append(targets[i])
            meta.append(
                {"Key": key, "Player": names[i], "Team": teams[i], "Year": int(years[i]), "Pos": season_pos[i]}
            )

    return SequenceData(
        X=np.asarray(X, dtype=np.float32).reshape(-1, seq_len, len(features)),
        pos=np.asarray(pos, dtype=np.int64).reshape(-1, seq_len),
        y=np.asarray(y, dtype=np.float32),
        meta=pd.DataFrame(meta, columns=["Key", "Player", "Team", "Year", "Pos"]),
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


def make_loader(
    X: np.ndarray,
    pos: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int | None = None,
    scale: np.ndarray | None = None,
) -> DataLoader:
    """Batches of (X, position ids, target, scale).

    ``scale`` is the per-example factor that converts target units back to points
    (the target std of that example's position); it defaults to 1.
    """
    y = np.asarray(y)
    scale = np.ones(len(y)) if scale is None else np.asarray(scale)
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(pos, dtype=torch.long),
        torch.tensor(y, dtype=torch.float32).unsqueeze(1),
        torch.tensor(scale, dtype=torch.float32).unsqueeze(1),
    )
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)
