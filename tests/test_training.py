from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from src.data.load import make_doc_loader, make_loader
from src.models.lstm import LSTMForecaster
from src.models.ra_dt_lstm import RADTLSTM
from src.training.helper import RunLogger, save_run
from src.training.losses import DualTaskLoss
from src.training.predict import predict
from src.training.seeds import set_seed
from src.training.train import fit


def test_set_seed():
    set_seed(13)
    a = np.random.rand(3)
    set_seed(13)
    b = np.random.rand(3)
    assert np.allclose(a, b)


def test_dual_task_loss():
    loss = DualTaskLoss(lam=0.5)
    value = loss(torch.zeros(4), torch.zeros(4), torch.zeros(4), torch.zeros(4))
    assert torch.isfinite(value)


def test_single_task_losses():
    pred = torch.tensor([0.1, -0.2, 0.0, 0.3])
    logit = torch.tensor([0.2, -0.3, 0.1, -0.1])
    target_ret = torch.tensor([0.0, -0.1, 0.1, 0.2])
    target_dir = torch.tensor([1.0, 0.0, 1.0, 1.0])
    reg = DualTaskLoss(task="regression_only")(pred, logit, target_ret, target_dir)
    expected = torch.nn.HuberLoss()(pred, target_ret)
    assert torch.allclose(reg, expected)
    clf = DualTaskLoss(lam=0.5, task="classification_only")(pred, logit, target_ret, target_dir)
    expected_clf = 0.5 * torch.nn.BCEWithLogitsLoss()(logit, target_dir)
    assert torch.allclose(clf, expected_clf)


def test_fit():
    set_seed(0)
    n, t, f = 32, 10, 3
    X = torch.randn(n, t, f)
    yret = torch.randn(n)
    ydir = (yret > 0).float()
    loader = DataLoader(TensorDataset(X, yret, ydir), batch_size=8)
    model = LSTMForecaster(f, hidden=8, layers=1)
    model, history, best_val = fit(
        model, loader, loader, max_epochs=3, patience=1, lr=1e-2
    )
    assert len(history["train"]) == len(history["val"]) <= 3
    assert best_val == min(history["val"])


def test_make_loader_scales_target():
    X = np.random.default_rng(0).normal(size=(5, 3, 2)).astype(np.float32)
    yret = np.array([-1.0, 0.0, 1.0, 2.0, 3.0])
    ydir = (yret > 0).astype(int)
    loader = make_loader(X, yret, ydir, ret_mean=1.0, ret_std=2.0, batch_size=5)
    xb, yb_ret, yb_dir = next(iter(loader))
    assert xb.dtype == torch.float32
    assert xb.shape == (5, 3, 2)
    assert torch.allclose(yb_ret, torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0]))


def test_predict_returns_raw_returns():
    model = LSTMForecaster(2, hidden=4, layers=1).eval()
    with torch.no_grad():
        for p in model.reg_head.parameters():
            p.zero_()
    X = torch.randn(6, 3, 2)
    loader = DataLoader(TensorDataset(X, torch.zeros(6), torch.zeros(6)), batch_size=3)
    yret_pred, prob_up = predict(model, loader, ret_mean=1.0, ret_std=2.0)
    assert yret_pred.shape == (6,)
    assert np.allclose(yret_pred, 1.0)
    assert ((prob_up >= 0) & (prob_up <= 1)).all()


def test_fit_tensorboard():
    with tempfile.TemporaryDirectory() as tmp:
        set_seed(0)
        X = torch.randn(16, 5, 2)
        loader = DataLoader(TensorDataset(X, torch.randn(16), torch.zeros(16)), batch_size=8)
        model = LSTMForecaster(2, hidden=4, layers=1)
        fit(model, loader, loader, max_epochs=1, patience=1, log_dir=tmp)
        assert any(Path(tmp).glob("events.out.tfevents.*"))


def test_run_logger():
    with tempfile.TemporaryDirectory() as tmp:
        logger = RunLogger(tmp)
        logger.scalars({"loss/train": 0.5, "loss/val": 0.6}, step=1)
        logger.scalar("loss/best_val", 0.6, 1)
        logger.close()
        assert any(Path(tmp).glob("events.out.tfevents.*"))


def test_save_run():
    with tempfile.TemporaryDirectory() as tmp:
        frame = pd.DataFrame(
            {"date": ["2024-01-01"], "yret_true": [0.01], "yret_pred": [0.0]}
        )
        metrics = {"RMSE": 0.1, "MCC": 0.0}
        config = {"models": {"x": {}}, "seed": 42}
        out = save_run(tmp, frame, metrics, config, checkpoint={"w": torch.tensor([1.0])})
        assert (out / "predictions.csv").exists()
        assert (out / "metrics.json").exists()
        assert (out / "checkpoint.pt").exists()
        assert yaml.safe_load((out / "config.yaml").read_text()) == config


def test_fit_doc_loader():
    set_seed(0)
    n, t, f, k, d = 16, 8, 3, 4, 6
    Xp = torch.randn(n, t, f)
    Xd = torch.randn(n, k, d)
    mask = torch.ones(n, k, dtype=torch.bool)
    mask[0] = False
    yret = torch.randn(n)
    ydir = (yret > 0).float()
    loader = make_doc_loader(
        Xp.numpy(), Xd.numpy(), mask.numpy(), yret.numpy(), ydir.numpy(), 0.0, 1.0, 8
    )
    model = RADTLSTM(f, d, hidden=8, layers=1, cross_heads=4)
    model, history, best_val = fit(model, loader, loader, max_epochs=1, patience=1)
    pred_ret, prob_up = predict(model, loader, 0.0, 1.0)
    assert pred_ret.shape == (n,)
    assert prob_up.shape == (n,)
    assert len(history["train"]) == 1
    for task in ("regression_only", "classification_only"):
        model = RADTLSTM(f, d, hidden=8, layers=1, cross_heads=4)
        model, history, best_val = fit(
            model, loader, loader, max_epochs=1, patience=1, task=task
        )
        assert len(history["train"]) == 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
