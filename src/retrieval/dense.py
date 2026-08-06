from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from src.utils import ensure_dir


class DenseRetriever:
    def __init__(
        self,
        chunks: list[dict[str, Any]],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        embeddings: np.ndarray | None = None,
        batch_size: int = 32,
    ):
        self.chunks = chunks
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name)
        if embeddings is None:
            texts = [f"{c.get('title', '')}. {c['text']}".strip() for c in chunks]
            self.embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        else:
            self.embeddings = embeddings

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        query_vec = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]
        scores = self.embeddings @ query_vec
        ranked = np.argsort(-scores)[:top_k]
        results = []
        for rank, idx in enumerate(ranked, start=1):
            item = dict(self.chunks[int(idx)])
            item["score"] = float(scores[int(idx)])
            item["rank"] = rank
            results.append(item)
        return results

    def save(self, directory: str | Path) -> None:
        directory = ensure_dir(directory)
        np.save(directory / "embeddings.npy", self.embeddings)
        meta_path = directory / "dense_meta.npz"
        np.savez_compressed(
            meta_path,
            model_name=np.array(self.model_name),
            batch_size=np.array(self.batch_size),
        )

    @classmethod
    def load(cls, directory: str | Path, chunks: list[dict[str, Any]]) -> "DenseRetriever":
        directory = Path(directory)
        embeddings = np.load(directory / "embeddings.npy")
        meta = np.load(directory / "dense_meta.npz", allow_pickle=True)
        return cls(
            chunks=chunks,
            model_name=str(meta["model_name"]),
            embeddings=embeddings,
            batch_size=int(meta["batch_size"]),
        )
