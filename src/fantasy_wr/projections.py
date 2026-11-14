"""FantasyPros preseason projections, used as the industry baseline."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROJECTIONS_CSV

# FantasyPros name -> name used in fantasy_data.csv (both after normalization)
NAME_ALIASES = {
    "gabe davis": "gabriel davis",
    "hollywood brown": "marquise brown",
    "joshua palmer": "josh palmer",
    "kenny gainwell": "kenneth gainwell",
    "nyheim miller hines": "nyheim hines",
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
    points_col: str = "points_half",
) -> pd.Series:
    """Return FantasyPros projected points aligned to ``meta`` rows (NaN where unmatched).

    Matching is on normalized name + season. FantasyPros' ``team`` column reflects the
    player's current team rather than the team that season, so it is not used. When a
    name/season appears at several positions (e.g. two different Ryan Griffins), the
    projection at the row's own position (``meta["Pos"]``) wins.
    """
    keys = pd.DataFrame({
        "row": np.arange(len(meta)),
        "name_key": meta["Player"].map(normalize_name).to_numpy(),
        "season": meta["Year"].to_numpy(),
        "row_pos": meta["Pos"].to_numpy() if "Pos" in meta else None,
    })
    cand = keys.merge(
        projections[["name_key", "season", "pos", points_col]], on=["name_key", "season"], how="inner"
    )
    cand["_mismatch"] = (cand["pos"] != cand["row_pos"]).astype(int)
    best = cand.sort_values(["row", "_mismatch"]).drop_duplicates("row", keep="first").set_index("row")
    out = best[points_col].reindex(np.arange(len(meta))).to_numpy(dtype=np.float64)
    return pd.Series(out, index=meta.index, name="FantasyPros")
