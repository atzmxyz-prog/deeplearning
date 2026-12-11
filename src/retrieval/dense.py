from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from src.training.seeds import pick_device


def load_encoder(model_dir: str | Path, device: torch.device | None = None):
    device = pick_device() if device is None else device
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
    model.to(device).eval()
    return tokenizer, model, device


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


@torch.no_grad()
def encode_texts(
    texts: list[str],
    tokenizer,
    model,
    device: torch.device,
    batch_size: int = 32,
    max_length: int = 256,
) -> np.ndarray:
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        output = model(**batch)
        pooled = mean_pool(output.last_hidden_state, batch["attention_mask"])
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        vectors.append(pooled.cpu().numpy())
    return np.concatenate(vectors, axis=0) if vectors else np.empty((0, 0), dtype=np.float32)


def encode_query(
    text: str,
    tokenizer,
    model,
    device: torch.device,
    max_length: int = 256,
) -> np.ndarray:
    return encode_texts([text], tokenizer, model, device, 1, max_length)[0]


class DenseIndex:
    def __init__(self, embeddings: np.ndarray, doc_ids: list[str], dates: np.ndarray):
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.doc_ids = list(doc_ids)
        self.dates = np.asarray(dates, dtype="datetime64[ns]")
        self.doc_to_index = {doc: index for index, doc in enumerate(self.doc_ids)}

    @classmethod
    def from_frame(
        cls,
        docs: pd.DataFrame,
        model_dir: str | Path,
        batch_size: int = 32,
        max_length: int = 256,
        device: torch.device | None = None,
        progress: bool = False,
        encoder=None,
    ) -> "DenseIndex":
        tokenizer, model, device = (
            load_encoder(model_dir, device) if encoder is None else encoder
        )
        texts = docs["text"].astype(str).tolist()
        vectors = []
        for start in range(0, len(texts), batch_size):
            vectors.append(
                encode_texts(
                    texts[start : start + batch_size], tokenizer, model, device,
                    batch_size, max_length,
                )
            )
            if progress:
                print(f"encoded {min(start + batch_size, len(texts)):,} / {len(texts):,}")
        embeddings = np.concatenate(vectors, axis=0) if vectors else np.empty((0, 0), dtype=np.float32)
        return cls(embeddings, docs["doc_id"].astype(str).tolist(), docs["date_et"].to_numpy())

    def embedding(self, doc_id: str) -> np.ndarray | None:
        index = self.doc_to_index.get(doc_id)
        return None if index is None else self.embeddings[index]

    def search(self, query_vector: np.ndarray, k: int = 5, cutoff=None) -> list[dict]:
        if not len(self.embeddings):
            return []
        scores = self.embeddings @ np.asarray(query_vector, dtype=np.float32)
        if cutoff is not None:
            cutoff = np.datetime64(pd.Timestamp(cutoff))
            scores = np.where(self.dates <= cutoff, scores, -np.inf)
        order = np.argsort(-scores)
        results = []
        for index in order:
            if not np.isfinite(scores[index]):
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
        np.save(path.with_suffix(".npy"), self.embeddings.astype(np.float16))
        with open(path.with_suffix(".pkl"), "wb") as handle:
            pickle.dump({"doc_ids": self.doc_ids, "dates": self.dates}, handle)
        return path.with_suffix(".npy")

    @classmethod
    def load(cls, path: str | Path) -> "DenseIndex":
        path = Path(path)
        embeddings = np.load(path.with_suffix(".npy")).astype(np.float32)
        with open(path.with_suffix(".pkl"), "rb") as handle:
            payload = pickle.load(handle)
        return cls(embeddings, payload["doc_ids"], payload["dates"])
