"""Project-wide paths, feature definitions, splits and hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

STATS_CSV = DATA_DIR / "fantasy_data.csv"
PROJECTIONS_CSV = DATA_DIR / "fantasypros_projections_2022_2024.csv"

POSITION = "WR"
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
    "Rush_Yds", "Rush_TD",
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
    d_model: int = 64
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.1
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 100
    patience: int = 15
    seed: int = 42
