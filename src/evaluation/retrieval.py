from __future__ import annotations

import numpy as np
import pandas as pd


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return float("nan")
    hits = sum(doc in relevant for doc in ranked[:k])
    return hits / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return float("nan")
    hits = sum(doc in relevant for doc in ranked[:k])
    return hits / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for rank, doc in enumerate(ranked, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: list[str], relevance: dict[str, float], k: int) -> float:
    if k <= 0 or not relevance:
        return float("nan")
    gains = [(2 ** relevance.get(doc, 0.0) - 1) / np.log2(rank + 1) for rank, doc in enumerate(ranked[:k], start=1)]
    ideal = sorted(relevance.values(), reverse=True)[:k]
    ideal_gains = [(2**rel - 1) / np.log2(rank + 1) for rank, rel in enumerate(ideal, start=1)]
    denominator = sum(ideal_gains)
    return float(sum(gains) / denominator) if denominator else 0.0


def evaluate_queries(judgments: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    required = {"query_id", "doc_id", "relevance"}
    missing = required - set(judgments.columns)
    if missing:
        raise ValueError(f"judgments is missing columns: {sorted(missing)}")
    rows = []
    for query_id, group in judgments.groupby("query_id", sort=False):
        group = group.sort_values("rank") if "rank" in group.columns else group
        ranked = group["doc_id"].astype(str).tolist()
        relevance = dict(zip(group["doc_id"].astype(str), group["relevance"].astype(float)))
        relevant = {doc for doc, rel in relevance.items() if rel > 0}
        rows.append(
            {
                "query_id": query_id,
                f"precision@{k}": precision_at_k(ranked, relevant, k),
                f"recall@{k}": recall_at_k(ranked, relevant, k),
                "mrr": reciprocal_rank(ranked, relevant),
                f"ndcg@{k}": ndcg_at_k(ranked, relevance, k),
                "n_ranked": len(ranked),
                "n_relevant": len(relevant),
            }
        )
    return pd.DataFrame(rows)


def summary(metrics: pd.DataFrame) -> dict[str, float]:
    numeric = metrics.select_dtypes(include=[np.number])
    return {column: float(numeric[column].mean()) for column in numeric.columns}
