import pandas as pd
import pytest

from fantasy_wr.config import FEATURES


def _rows(key, name, seasons):
    """seasons: list of (year, position)."""
    rows = []
    for i, (year, pos) in enumerate(seasons):
        row = {f: float(i) for f in FEATURES}
        row.update(Player=name, Key=key, Pos=pos, Year=year, Tm="XXX")
        row["Points_half-ppr"] = 100.0 + 10 * i
        rows.append(row)
    return rows


@pytest.fixture
def toy_stats() -> pd.DataFrame:
    """
    Alpha: WR, 6 consecutive seasons                    -> 3 windows (targets 2013-2015)
    Beta:  WR with a gap year (2013 missing)            -> 1 window  (target 2017)
    Gamma: RB, 6 consecutive seasons                    -> 3 windows
    Delta: WR, listed at RB in 2011                     -> 2 windows (history is contiguous)
    Echo:  TE with a QB season in 2012 (QB is excluded) -> 0 windows
    """
    rows = (
        _rows("AaaA00", "Alpha Receiver", [(y, "WR") for y in range(2010, 2016)])
        + _rows("BbbB00", "Beta Receiver Jr.", [(y, "WR") for y in [2010, 2011, 2012, 2014, 2015, 2016, 2017]])
        + _rows("CccC00", "Gamma Back", [(y, "RB") for y in range(2010, 2016)])
        + _rows("DddD00", "Delta Hybrid", [(2010, "WR"), (2011, "RB"), (2012, "WR"), (2013, "WR"), (2014, "WR")])
        + _rows("EeeE00", "Echo End", [(2010, "TE"), (2011, "TE"), (2012, "QB"), (2013, "TE"), (2014, "TE")])
    )
    return pd.DataFrame(rows)
