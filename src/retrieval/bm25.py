from __future__ import annotations

import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
    "will", "with", "this", "but", "or", "not", "have", "had", "they", "their",
    "we", "you", "your", "our", "us", "i", "s", "t", "after", "before", "over",
    "under", "about", "into", "than", "then", "so", "if", "up", "down", "out",
}


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN_RE.findall(str(text).lower()) if len(token) > 1 and token not in STOPWORDS]


class BM25Index:
    def __init__(
        self,
        doc_ids: list[str],
        dates: np.ndarray,
        token_lists: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.doc_ids = list(doc_ids)
        self.dates = np.asarray(dates, dtype="datetime64[ns]")
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_freqs = [Counter(tokens) for tokens in token_lists]
        self.doc_len = np.asarray([len(tokens) for tokens in token_lists], dtype=float)
        self.avgdl = max(float(self.doc_len.mean()), 1e-9) if len(self.doc_len) else 1e-9
        self.n_docs = len(self.doc_ids)
        df = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for index, freqs in enumerate(self.doc_freqs):
            df.update(freqs.keys())
            for term, freq in freqs.items():
                self.postings.setdefault(term, []).append((index, freq))
        self.doc_df = dict(df)
        self.idf = {
            term: float(np.log(1 + (self.n_docs - count + 0.5) / (count + 0.5)))
            for term, count in self.doc_df.items()
        }

    @classmethod
    def from_frame(
        cls, docs: pd.DataFrame, k1: float = 1.5, b: float = 0.75
    ) -> "BM25Index":
        token_lists = [tokenize(text) for text in docs["text"]]
        return cls(
            docs["doc_id"].astype(str).tolist(),
            docs["date_et"].to_numpy(),
            token_lists,
            k1,
            b,
        )

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=float)
        terms = tokenize(query)
        if not terms or not self.n_docs:
            return scores
        for term in terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, freq in self.postings.get(term, ()):
                denom = freq + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += idf * freq * (self.k1 + 1) / denom
        return scores

    def search(self, query: str, k: int = 5, cutoff=None) -> list[dict]:
        scores = self.scores(query)
        if cutoff is not None:
            cutoff = np.datetime64(pd.Timestamp(cutoff))
            scores = np.where(self.dates <= cutoff, scores, -np.inf)
        order = np.argsort(-scores)
        results = []
        for index in order:
            if not np.isfinite(scores[index]) or scores[index] <= 0:
                break
            results.append(
                {
                    "doc_id": self.doc_ids[index],
                    "score": float(scores[index]),
                    "date_et": pd.Timestamp(self.dates[index]),
                }
            )
            if len(results) >= k:
                break
        return results

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            pickle.dump(
                {
                    "doc_ids": self.doc_ids,
                    "dates": self.dates,
                    "doc_freqs": self.doc_freqs,
                    "doc_len": self.doc_len,
                    "k1": self.k1,
                    "b": self.b,
                },
                handle,
            )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        with open(path, "rb") as handle:
            payload = pickle.load(handle)
        index = cls.__new__(cls)
        index.doc_ids = payload["doc_ids"]
        index.dates = payload["dates"]
        index.doc_freqs = payload["doc_freqs"]
        index.doc_len = payload["doc_len"]
        index.k1 = payload["k1"]
        index.b = payload["b"]
        index.avgdl = max(float(index.doc_len.mean()), 1e-9) if len(index.doc_len) else 1e-9
        index.n_docs = len(index.doc_ids)
        df = Counter()
        index.postings = {}
        for i, freqs in enumerate(index.doc_freqs):
            df.update(freqs.keys())
            for term, freq in freqs.items():
                index.postings.setdefault(term, []).append((i, freq))
        index.doc_df = dict(df)
        index.idf = {
            term: float(np.log(1 + (index.n_docs - count + 0.5) / (count + 0.5)))
            for term, count in index.doc_df.items()
        }
        return index
