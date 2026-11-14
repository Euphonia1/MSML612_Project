"""Project-wide paths, feature definitions, splits and hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

STATS_CSV = DATA_DIR / "fantasy_data.csv"
PROJECTIONS_CSV = DATA_DIR / "fantasypros_projections_2022_2024.csv"

# Skill positions modelled. QBs are excluded: their points come mostly from passing,
# which the feature set does not cover.
POSITIONS: tuple[str, ...] = ("WR", "TE", "RB")
POSITION_IDS = {p: i for i, p in enumerate(POSITIONS)}
TARGET = "Points_half-ppr"
SEQ_LEN = 3  # number of historical seasons per example

FEATURES: list[str] = [
    # Player information
    "Age", "G", "GS", "Exp",
    # Receiving statistics
    "Rec_Tgt", "Rec_Rec", "Rec_Yds", "Rec_TD", "Rec_Y/R", "Rec_Catch%",
    # Receiving per-game statistics
    "Rec_Tgt_per_game", "Rec_Rec_per_game", "Rec_Yds_per_game", "Rec_TD_per_game",
    # Rushing statistics
    "Rush_Att", "Rush_Yds", "Rush_TD", "Rush_Y/A",
    "Rush_Att_per_game", "Rush_Yds_per_game", "Rush_TD_per_game",
    # General offensive statistics
    "Fmb", "FmbLost", "Scrim_TD", "Scrim_Yds", "Touches",
    # Per-game offensive statistics
    "Touches_per_game", "Scrim_Yds_per_game",
    # Fantasy metrics
    "Points_VORP_half-ppr", "PPG_VORP_half-ppr", "Points_half-ppr",
]


@dataclass(frozen=True)
class SplitConfig:
    """Chronological splits, keyed on the *target* season."""

    min_year: int = 2000
    max_year: int = 2024
    train: tuple[int, int] = (2003, 2018)
    val: tuple[int, int] = (2019, 2021)
    test: tuple[int, int] = (2022, 2024)


@dataclass
class TrainConfig:
    # Architecture
    d_model: int = 64
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.1

    # Target / objective
    # "raw":          predict points directly (original notebook behaviour)
    # "standardized": predict z-scored points
    # "residual":     predict z-scored (next season - previous season) and add last season back
    # Standardization statistics are computed separately for each target position.
    target_mode: str = "residual"
    loss: str = "huber"            # "huber" | "mse"
    huber_delta: float = 1.0       # in standardized target units

    # Optimisation
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    min_lr_ratio: float = 0.05     # cosine decays to lr * min_lr_ratio
    grad_clip: float = 1.0
    epochs: int = 100
    patience: int = 15
    early_stop_metric: str = "mae"  # "mae" | "mse" (on validation, in points)

    # Ensembling / evaluation protocol
    seed: int = 42
    n_seeds: int = 5               # ensemble members, seeds seed .. seed + n_seeds - 1
    refit: bool = True             # retrain on train+val for the median best epoch before testing
