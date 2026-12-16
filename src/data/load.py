from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def load_price_windows(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def make_loader(
    X: np.ndarray,
    yret: np.ndarray,
    ydir: np.ndarray,
    ret_mean: float,
    ret_std: float,
    batch_size: int = 256,
    shuffle: bool = False,
) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor((yret - ret_mean) / ret_std, dtype=torch.float32),
        torch.tensor(ydir, dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def make_fusion_loader(
    X_price: np.ndarray,
    X_news: np.ndarray,
    yret: np.ndarray,
    ydir: np.ndarray,
    ret_mean: float,
    ret_std: float,
    batch_size: int = 256,
    shuffle: bool = False,
) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(X_price, dtype=torch.float32),
        torch.tensor(X_news, dtype=torch.float32),
        torch.tensor((yret - ret_mean) / ret_std, dtype=torch.float32),
        torch.tensor(ydir, dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def make_doc_loader(
    X_price: np.ndarray,
    X_docs: np.ndarray,
    mask: np.ndarray,
    yret: np.ndarray,
    ydir: np.ndarray,
    ret_mean: float,
    ret_std: float,
    batch_size: int = 256,
    shuffle: bool = False,
) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(X_price, dtype=torch.float32),
        torch.tensor(X_docs, dtype=torch.float32),
        torch.tensor(mask, dtype=torch.bool),
        torch.tensor((yret - ret_mean) / ret_std, dtype=torch.float32),
        torch.tensor(ydir, dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
