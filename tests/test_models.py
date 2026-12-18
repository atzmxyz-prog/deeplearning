from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.models.attention import AttentionBiLSTM
from src.models.fusion import ConcatFusion
from src.models.ra_dt_lstm import RADTLSTM
from src.models.bilstm import BiLSTMForecaster
from src.models.lstm import LSTMForecaster
from src.models.xgboost import make_xgboost, summarize_windows


def test_lstm_forward():
    model = LSTMForecaster(8).eval()
    yret, logit = model(torch.randn(4, 60, 8))
    assert yret.shape == (4,)
    assert logit.shape == (4,)


def test_bilstm_forward():
    model = BiLSTMForecaster(8).eval()
    yret, logit = model(torch.randn(3, 60, 8))
    assert yret.shape == (3,)
    assert logit.shape == (3,)


def test_attention_bilstm_forward():
    model = AttentionBiLSTM(8).eval()
    yret, logit = model(torch.randn(3, 60, 8))
    assert yret.shape == (3,)
    assert logit.shape == (3,)


def test_xgboost_fit_predict():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 60, 8))
    y = rng.normal(size=20)
    F = summarize_windows(X)
    assert F.shape == (20, 24)
    model = make_xgboost(n_estimators=5)
    model.fit(F, y)
    assert model.predict(F).shape == (20,)


def test_concat_fusion_forward():
    model = ConcatFusion(8, news_dim=16, hidden=8, layers=1).eval()
    yret, logit = model(torch.randn(3, 60, 8), torch.randn(3, 16))
    assert yret.shape == (3,)
    assert logit.shape == (3,)


def test_ra_dt_lstm_forward_with_masked_docs():
    model = RADTLSTM(8, news_dim=16, hidden=8, layers=1, cross_heads=4).eval()
    price = torch.randn(3, 60, 8)
    docs = torch.randn(3, 5, 16)
    mask = torch.tensor([[True, True, False, False, False], [True, False, False, False, False], [False, False, False, False, False]])
    yret, logit = model(price, docs, mask)
    assert yret.shape == (3,)
    assert logit.shape == (3,)
    assert torch.isfinite(yret).all()
    assert torch.isfinite(logit).all()


def test_ra_dt_lstm_fusion_ablations():
    price = torch.randn(3, 60, 8)
    docs = torch.randn(3, 5, 16)
    mask = torch.tensor([[True, True, False, False, False], [True, False, False, False, False], [False, False, False, False, False]])
    for fusion in ("no_cross_attention", "no_gated_fusion"):
        model = RADTLSTM(8, news_dim=16, hidden=8, layers=1, cross_heads=4, fusion=fusion).eval()
        yret, logit = model(price, docs, mask)
        assert yret.shape == (3,)
        assert logit.shape == (3,)
        assert torch.isfinite(yret).all()
        assert torch.isfinite(logit).all()
    try:
        RADTLSTM(8, news_dim=16, hidden=8, layers=1, fusion="unknown")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown fusion did not fail")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
