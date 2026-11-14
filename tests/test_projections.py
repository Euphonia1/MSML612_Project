import numpy as np
import pandas as pd

from fantasy_wr.projections import attach_projections, normalize_name


def test_normalize_name():
    assert normalize_name("Michael Pittman Jr.") == "michael pittman"
    assert normalize_name("Ja'Marr Chase") == "jamarr chase"
    assert normalize_name("Amon-Ra St. Brown") == "amon ra st brown"
    assert normalize_name("Patrick Mahomes II") == "patrick mahomes"
    assert normalize_name("Hollywood Brown") == normalize_name("Marquise Brown")
    assert normalize_name("Gabe Davis") == normalize_name("Gabriel Davis")
    assert normalize_name("Kenny Gainwell") == normalize_name("Kenneth Gainwell")
    assert normalize_name("Nyheim Miller-Hines") == normalize_name("Nyheim Hines")


def _proj():
    proj = pd.DataFrame({
        "season": [2022, 2023, 2022, 2022],
        "player": ["Alpha Receiver", "Alpha Receiver", "Ryan Griffin", "Ryan Griffin"],
        "pos": ["WR", "WR", "QB", "TE"],
        "points_half": [150.0, 160.0, 5.0, 40.0],
    })
    proj["name_key"] = proj["player"].map(normalize_name)
    return proj


def test_attach_projections_matches_on_name_and_season():
    meta = pd.DataFrame({
        "Player": ["Alpha Receiver", "Alpha Receiver", "Nobody"],
        "Year": [2023, 2024, 2022],
        "Pos": ["WR", "WR", "RB"],
    })
    out = attach_projections(meta, _proj())
    assert out.iloc[0] == 160.0
    assert np.isnan(out.iloc[1])  # no 2024 projection
    assert np.isnan(out.iloc[2])


def test_attach_projections_prefers_row_position():
    meta = pd.DataFrame({"Player": ["Ryan Griffin", "Ryan Griffin"], "Year": [2022, 2022], "Pos": ["TE", "QB"]})
    out = attach_projections(meta, _proj())
    assert out.tolist() == [40.0, 5.0]


def test_attach_projections_preserves_index():
    meta = pd.DataFrame({"Player": ["Alpha Receiver"], "Year": [2022], "Pos": ["WR"]}, index=[17])
    out = attach_projections(meta, _proj())
    assert out.index.tolist() == [17] and out.loc[17] == 150.0
