import numpy as np

from fantasy_wr.config import FEATURES, POSITION_IDS, SplitConfig
from fantasy_wr.data import SequenceData, SequenceScaler, build_sequences, split_by_year


def _build(stats, **kw):
    return build_sequences(stats, year_range=(2000, 2024), **kw)


def test_build_sequences_shapes_and_targets(toy_stats):
    data = _build(toy_stats)
    assert data.X.shape == (9, 3, len(FEATURES))
    assert data.pos.shape == (9, 3)
    assert data.meta.groupby("Key").size().to_dict() == {"AaaA00": 3, "BbbB00": 1, "CccC00": 3, "DddD00": 2}

    alpha = (data.meta["Key"] == "AaaA00").to_numpy()
    assert data.meta.loc[alpha, "Year"].tolist() == [2013, 2014, 2015]
    assert data.y[alpha].tolist() == [130.0, 140.0, 150.0]  # target = season after the window


def test_gap_years_and_excluded_positions_break_windows(toy_stats):
    data = _build(toy_stats)
    assert data.meta.loc[data.meta["Key"] == "BbbB00", "Year"].tolist() == [2017]
    assert "EeeE00" not in set(data.meta["Key"])  # QB season in the middle


def test_position_switch_keeps_history_and_records_positions(toy_stats):
    data = _build(toy_stats)
    delta = data.subset((data.meta["Key"] == "DddD00").to_numpy())
    assert delta.meta["Year"].tolist() == [2013, 2014]
    assert delta.pos[0].tolist() == [POSITION_IDS["WR"], POSITION_IDS["RB"], POSITION_IDS["WR"]]
    assert set(delta.meta["Pos"]) == {"WR"}


def test_single_position_build(toy_stats):
    data = _build(toy_stats, positions=("WR",))
    assert set(data.meta["Pos"]) == {"WR"}
    # Delta's RB season is excluded, so only the 2012-2014 window -> no target left
    assert data.meta.groupby("Key").size().to_dict() == {"AaaA00": 3, "BbbB00": 1}


def test_for_position_and_concat(toy_stats):
    data = _build(toy_stats)
    wr, rb = data.for_position("WR"), data.for_position("RB")
    assert len(wr) == 6 and len(rb) == 3
    both = SequenceData.concat(wr, rb)
    assert len(both) == 9 and both.pos.shape == (9, 3)
    assert (both.target_pos == np.array([POSITION_IDS["WR"]] * 6 + [POSITION_IDS["RB"]] * 3)).all()


def test_split_by_year_is_chronological(toy_stats):
    data = _build(toy_stats)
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
