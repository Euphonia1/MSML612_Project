import numpy as np

from fantasy_wr.config import FEATURES, SplitConfig
from fantasy_wr.data import SequenceScaler, build_sequences, split_by_year


def test_build_sequences_shapes_and_targets(toy_stats):
    data = build_sequences(toy_stats, year_range=(2000, 2024))
    # Alpha: 6 seasons -> 3 windows. Beta: only 2014-2017 is gap-free -> 1 window. RB excluded.
    assert data.X.shape == (4, 3, len(FEATURES))
    assert set(data.meta["Key"]) == {"AaaA00", "BbbB00"}

    alpha = data.meta.index[data.meta["Key"] == "AaaA00"]
    assert data.meta.loc[alpha, "Year"].tolist() == [2013, 2014, 2015]
    # Target is the season after the 3-season window
    assert data.y[alpha].tolist() == [130.0, 140.0, 150.0]


def test_gap_years_are_skipped(toy_stats):
    data = build_sequences(toy_stats, year_range=(2000, 2024))
    beta = data.meta[data.meta["Key"] == "BbbB00"]
    assert beta["Year"].tolist() == [2017]


def test_split_by_year_is_chronological(toy_stats):
    data = build_sequences(toy_stats, year_range=(2000, 2024))
    parts = split_by_year(data, SplitConfig(train=(2000, 2013), val=(2014, 2014), test=(2015, 2017)))
    assert parts["train"].meta["Year"].max() < parts["val"].meta["Year"].min()
    assert parts["val"].meta["Year"].max() < parts["test"].meta["Year"].min()
    assert sum(len(p) for p in parts.values()) == len(data)


def test_scaler_fits_on_train_only():
    rng = np.random.default_rng(0)
    train = rng.normal(5, 2, size=(50, 3, 4)).astype(np.float32)
    other = rng.normal(50, 2, size=(10, 3, 4)).astype(np.float32)
    scaler = SequenceScaler().fit(train)
    assert np.allclose(scaler.transform(train).reshape(-1, 4).mean(axis=0), 0, atol=1e-5)
    assert scaler.transform(other).mean() > 10  # not re-centred on the held-out data
