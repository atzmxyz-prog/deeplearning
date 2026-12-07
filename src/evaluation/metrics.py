from __future__ import annotations

import numpy as np
import pandas as pd


def mcc_score(y_true, y_pred) -> float:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_pred).astype(int)
    tp = int(((p == 1) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / denom) if denom else 0.0


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    err = np.asarray(y_true) - np.asarray(y_pred)
    return {
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAE": float(np.mean(np.abs(err))),
    }


def direction_accuracy(y_true, y_pred) -> float:
    return float(((np.asarray(y_pred) > 0).astype(int) == (np.asarray(y_true) > 0).astype(int)).mean())


def classification_metrics(
    y_true, score, threshold: float = 0.5
) -> dict[str, float]:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    p = (s >= threshold).astype(int)
    tp = int(((p == 1) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    acc = (tp + tn) / max(len(y), 1)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    ranks = pd.Series(s).rank().to_numpy()
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    auc = (
        float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
        if n_pos and n_neg
        else float("nan")
    )
    return {
        "Accuracy": float(acc),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "MCC": mcc_score(y, p),
        "ROC_AUC": auc,
    }


def classification_from_return(y_true_ret, y_score_ret) -> dict[str, float]:
    y = (np.asarray(y_true_ret) > 0).astype(int)
    score = (np.asarray(y_score_ret) > 0).astype(float)
    return classification_metrics(y, score)
