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


def test_attach_projections_matches_on_name_and_season():
    proj = pd.DataFrame({
        "season": [2022, 2023, 2022, 2022],
        "player": ["Alpha Receiver", "Alpha Receiver", "Ryan Griffin", "Ryan Griffin"],
        "pos": ["WR", "WR", "QB", "WR"],
        "points_half": [150.0, 160.0, 5.0, 40.0],
    })
    proj["name_key"] = proj["player"].map(normalize_name)
    meta = pd.DataFrame({
        "Player": ["Alpha Receiver", "Alpha Receiver", "Ryan Griffin", "Nobody"],
        "Year": [2023, 2024, 2022, 2022],
    })
    out = attach_projections(meta, proj)
    assert out.iloc[0] == 160.0
    assert np.isnan(out.iloc[1])          # no 2024 projection
    assert out.iloc[2] == 40.0            # WR row preferred over the QB with the same name
    assert np.isnan(out.iloc[3])
