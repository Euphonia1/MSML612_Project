import numpy as np
import torch

from fantasy_wr.baselines import POINTS_IDX, previous_season, three_season_average
from fantasy_wr.config import TrainConfig
from fantasy_wr.data import make_loader
from fantasy_wr.evaluate import regression_metrics
from fantasy_wr.model import FantasyTransformer
from fantasy_wr.train import predict, train_model


def test_forward_shape():
    model = FantasyTransformer(input_dim=26)
    assert model(torch.randn(8, 3, 26)).shape == (8, 1)


def test_baselines():
    X = np.zeros((2, 3, 26), dtype=np.float32)
    X[:, :, POINTS_IDX] = [[10, 20, 30], [0, 0, 90]]
    assert previous_season(X).tolist() == [30, 90]
    assert three_season_average(X).tolist() == [20, 30]


def test_metrics_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    m = regression_metrics(y, y)
    assert m["MAE"] == 0 and m["RMSE"] == 0 and m["R2"] == 1 and m["Spearman"] == 1


def test_training_reduces_loss():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(128, 3, 4)).astype(np.float32)
    y = (X[:, -1, 0] * 10).astype(np.float32)
    loader = make_loader(X, y, batch_size=32, shuffle=True)
    eval_loader = make_loader(X, y, batch_size=32, shuffle=False)
    model = FantasyTransformer(input_dim=4, d_model=16, nhead=2, num_layers=1, dim_feedforward=32)
    history = train_model(model, loader, eval_loader, TrainConfig(epochs=30, patience=30), torch.device("cpu"), verbose=False)
    assert history.val_loss[history.best_epoch - 1] < history.val_loss[0]
    assert predict(model, eval_loader, torch.device("cpu")).shape == (128,)
