import numpy as np
import pandas as pd
import pytest

from fantasy_wr.config import FEATURES


@pytest.fixture
def toy_stats() -> pd.DataFrame:
    """Two WRs and one RB. Player B has a gap year (2013 missing)."""
    rows = []
    for key, name, pos, years in [
        ("AaaA00", "Alpha Receiver", "WR", range(2010, 2016)),   # 6 consecutive seasons
        ("BbbB00", "Beta Receiver Jr.", "WR", [2010, 2011, 2012, 2014, 2015, 2016, 2017]),
        ("CccC00", "Gamma Back", "RB", range(2010, 2016)),
    ]:
        for i, year in enumerate(years):
            row = {f: float(i) for f in FEATURES}
            row.update(Player=name, Key=key, Pos=pos, Year=year, Tm="XXX")
            row["Points_half-ppr"] = 100.0 + 10 * i
            rows.append(row)
    return pd.DataFrame(rows)
