from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from src.utils import ensure_dir, simple_tokenize


class BM25Retriever:
    def __init__(self, chunks: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.tokenized = [simple_tokenize(c["text"]) for c in chunks]
        self.index = BM25Okapi(self.tokenized, k1=k1, b=b)

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        tokens = simple_tokenize(query)
        if not tokens:
            return []
        scores = self.index.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for rank, idx in enumerate(ranked, start=1):
            item = dict(self.chunks[idx])
            item["score"] = float(scores[idx])
            item["rank"] = rank
            results.append(item)
        return results

    def save(self, path: str | Path) -> None:
        path = Path(path)
        ensure_dir(path.parent)
        with open(path, "wb") as f:
            pickle.dump({"chunks": self.chunks, "k1": self.k1, "b": self.b}, f)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Retriever":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        return cls(payload["chunks"], k1=payload["k1"], b=payload["b"])
