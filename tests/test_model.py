import numpy as np
import pandas as pd
import pytest
import torch

from fantasy_wr.baselines import POINTS_IDX, previous_season, three_season_average
from fantasy_wr.config import FEATURES, POSITION_IDS, TrainConfig
from fantasy_wr.data import SequenceData
from fantasy_wr.evaluate import regression_metrics
from fantasy_wr.model import FantasyTransformer
from fantasy_wr.train import TargetTransform, fit_transformer, warmup_cosine

N_FEAT = len(FEATURES)
SMALL = dict(d_model=16, nhead=2, num_layers=1, dim_feedforward=32)


def _toy(n=180, seed=0, positions=("WR", "TE", "RB")):
    """Synthetic data where TEs score on a smaller scale than WR/RB."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3, N_FEAT)).astype(np.float32)
    pos_names = np.array(positions)[rng.integers(len(positions), size=n)]
    scale = np.where(pos_names == "TE", 0.5, 1.0)
    X[:, :, POINTS_IDX] = rng.uniform(0, 250, size=(n, 3)) * scale[:, None]
    y = (X[:, -1, POINTS_IDX] + 20 * X[:, -1, 0] * scale).astype(np.float32)
    pos = np.repeat(np.array([POSITION_IDS[p] for p in pos_names])[:, None], 3, axis=1)
    return SequenceData(X, pos, y, pd.DataFrame({"Year": np.arange(n), "Pos": pos_names}))


def test_forward_shape():
    model = FantasyTransformer(input_dim=N_FEAT)
    x, pos = torch.randn(8, 3, N_FEAT), torch.randint(0, 3, (8, 3))
    assert model(x, pos).shape == (8, 1)


def test_position_embedding_changes_output():
    torch.manual_seed(0)
    model = FantasyTransformer(input_dim=N_FEAT).eval()
    torch.nn.init.normal_(model.position_embedding.weight, std=1.0)
    x = torch.randn(1, 3, N_FEAT)
    a = model(x, torch.zeros(1, 3, dtype=torch.long))
    b = model(x, torch.ones(1, 3, dtype=torch.long))
    assert not torch.allclose(a, b)


def test_baselines():
    X = np.zeros((2, 3, N_FEAT), dtype=np.float32)
    X[:, :, POINTS_IDX] = [[10, 20, 30], [0, 0, 90]]
    assert previous_season(X).tolist() == [30, 90]
    assert three_season_average(X).tolist() == [20, 30]


def test_metrics_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    m = regression_metrics(y, y)
    assert m["MAE"] == 0 and m["RMSE"] == 0 and m["R2"] == 1 and m["Spearman"] == 1


@pytest.mark.parametrize("mode", ["raw", "standardized", "residual"])
def test_target_transform_roundtrip_and_per_position_stats(mode):
    d = _toy()
    tt = TargetTransform(mode).fit(d)
    z = tt.transform(d)
    assert np.allclose(tt.inverse(d, z), d.y, atol=1e-3)
    if mode != "raw":
        for p in np.unique(d.target_pos):
            zp = z[d.target_pos == p]
            assert abs(zp.mean()) < 1e-4 and abs(zp.std() - 1) < 1e-3
        assert tt.std[POSITION_IDS["TE"]] < tt.std[POSITION_IDS["WR"]]


def test_target_transform_rejects_unknown_mode_and_unseen_position():
    with pytest.raises(ValueError):
        TargetTransform("bogus")
    tt = TargetTransform("standardized").fit(_toy(positions=("WR",)))
    with pytest.raises(ValueError):
        tt.transform(_toy(positions=("TE",)))


def test_warmup_cosine_schedule():
    fn = warmup_cosine(warmup=5, total=100, min_ratio=0.05)
    assert fn(0) == pytest.approx(0.2)
    assert fn(4) == pytest.approx(1.0)
    assert fn(99) == pytest.approx(0.05, abs=0.01)
    assert all(fn(e) >= fn(e + 1) for e in range(5, 99))


def test_fit_transformer_learns_and_refits():
    train, val = _toy(seed=0), _toy(n=64, seed=1)
    cfg = TrainConfig(**SMALL, epochs=30, patience=30)
    fm = fit_transformer(train, val, cfg, seed=0, device=torch.device("cpu"))
    h = fm.history
    assert h.val_mae[h.best_epoch - 1] < h.val_mae[0]
    assert fm.predict(val).shape == (64,)

    refit = fit_transformer(train, None, cfg, seed=0, device=torch.device("cpu"), max_epochs=7)
    assert len(refit.history.train_mae) == 7 and refit.history.best_epoch == 7
    assert refit.history.val_mae == []


def test_fit_transformer_is_deterministic():
    train, val = _toy(seed=0), _toy(n=64, seed=1)
    cfg = TrainConfig(**SMALL, epochs=5)
    a = fit_transformer(train, val, cfg, seed=3, device=torch.device("cpu")).predict(val)
    b = fit_transformer(train, val, cfg, seed=3, device=torch.device("cpu")).predict(val)
    assert np.allclose(a, b)
