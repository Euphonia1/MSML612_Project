"""FantasyPros preseason projections, used as the industry baseline."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import POSITION, PROJECTIONS_CSV

# FantasyPros name -> name used in fantasy_data.csv (both after normalization)
NAME_ALIASES = {
    "gabe davis": "gabriel davis",
    "hollywood brown": "marquise brown",
    "joshua palmer": "josh palmer",
}

_SUFFIX_RE = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def normalize_name(name: str) -> str:
    """Lowercase, strip punctuation and generational suffixes, apply known aliases."""
    n = str(name).lower()
    n = n.replace(".", "").replace("'", "").replace("’", "").replace("-", " ")
    n = _SUFFIX_RE.sub("", n)
    n = re.sub(r"\s+", " ", n).strip()
    return NAME_ALIASES.get(n, n)


def load_fantasypros(path: Path | str = PROJECTIONS_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["name_key"] = df["player"].map(normalize_name)
    return df


def attach_projections(
    meta: pd.DataFrame,
    projections: pd.DataFrame,
    position: str = POSITION,
    points_col: str = "points_half",
) -> pd.Series:
    """Return FantasyPros projected points aligned to ``meta`` rows (NaN where unmatched).

    Matching is on normalized name + season. FantasyPros' ``team`` column reflects the
    player's current team rather than the team that season, so it is not used. When a
    name/season appears at multiple positions, the row at ``position`` wins.
    """
    proj = projections.assign(_pos_rank=(projections["pos"] != position).astype(int))
    proj = (
        proj.sort_values("_pos_rank")
        .drop_duplicates(["name_key", "season"], keep="first")
        [["name_key", "season", points_col]]
    )
    keys = pd.DataFrame({"name_key": meta["Player"].map(normalize_name), "season": meta["Year"]})
    merged = keys.merge(proj, on=["name_key", "season"], how="left", validate="many_to_one")
    return pd.Series(merged[points_col].to_numpy(dtype=np.float64), index=meta.index, name="FantasyPros")
