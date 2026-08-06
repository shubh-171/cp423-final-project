from __future__ import annotations

from pathlib import Path
from typing import Any

from src.corpus.chunk import chunk_documents
from src.corpus.download import download_corpus
from src.corpus.preprocess import preprocess_documents
from src.generation.llm import LocalLLM
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.utils import ensure_dir, read_jsonl, set_seed, write_jsonl


class RAGPipeline:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        set_seed(config["seed"])
        self.chunks: list[dict[str, Any]] = []
        self.bm25: BM25Retriever | None = None
        self.dense: DenseRetriever | None = None
        self.llm: LocalLLM | None = None

    def build_corpus(self, force: bool = False) -> list[dict[str, Any]]:
        raw_path = Path(self.config["corpus"]["raw_path"])
        processed_path = Path(self.config["corpus"]["processed_path"])

        if raw_path.exists() and not force:
            documents = read_jsonl(raw_path)
        else:
            documents = download_corpus(
                source=self.config["corpus"].get("source", "rfc"),
                target_size=self.config["corpus"]["target_size"],
                output_path=raw_path,
            )

        if processed_path.exists() and not force:
            self.chunks = read_jsonl(processed_path)
            return self.chunks

        documents = preprocess_documents(documents)
        self.chunks = chunk_documents(
            documents,
            max_tokens=self.config["corpus"]["max_chunk_tokens"],
            overlap_tokens=self.config["corpus"]["chunk_overlap_tokens"],
        )
        write_jsonl(processed_path, self.chunks)
        return self.chunks

    def build_indexes(self, force: bool = False) -> None:
        if not self.chunks:
            self.chunks = read_jsonl(self.config["corpus"]["processed_path"])

        index_dir = ensure_dir(self.config["retrieval"]["index_dir"])
        bm25_path = index_dir / "bm25.pkl"
        dense_dir = index_dir / "dense"

        if bm25_path.exists() and not force:
            self.bm25 = BM25Retriever.load(bm25_path)
        else:
            self.bm25 = BM25Retriever(
                self.chunks,
                k1=self.config["retrieval"]["bm25"]["k1"],
                b=self.config["retrieval"]["bm25"]["b"],
            )
            self.bm25.save(bm25_path)

        if (dense_dir / "embeddings.npy").exists() and not force:
            self.dense = DenseRetriever.load(dense_dir, self.chunks)
        else:
            self.dense = DenseRetriever(
                self.chunks,
                model_name=self.config["retrieval"]["dense"]["model_name"],
                batch_size=self.config["retrieval"]["dense"]["batch_size"],
            )
            self.dense.save(dense_dir)

    def load_llm(self) -> LocalLLM:
        if self.llm is None:
            gen = self.config["generation"]
            self.llm = LocalLLM(
                model_name=gen["model_name"],
                max_new_tokens=gen["max_new_tokens"],
                temperature=gen["temperature"],
                top_p=gen["top_p"],
                seed=self.config["seed"],
                max_chars_per_chunk=gen.get("max_chars_per_chunk", 900),
            )
        return self.llm

    def retrieve(self, query: str, method: str = "bm25", top_k: int | None = None) -> list[dict[str, Any]]:
        top_k = top_k or self.config["retrieval"]["top_k"]
        if method == "bm25":
            assert self.bm25 is not None
            return self.bm25.retrieve(query, top_k=top_k)
        if method == "dense":
            assert self.dense is not None
            return self.dense.retrieve(query, top_k=top_k)
        raise ValueError(f"Unknown retrieval method: {method}")

    def answer(
        self,
        question: str,
        method: str = "dense",
        top_k: int | None = None,
        use_context: bool = True,
    ) -> dict[str, Any]:
        llm = self.load_llm()
        chunks: list[dict[str, Any]] = []
        if use_context:
            chunks = self.retrieve(question, method=method, top_k=top_k)
        answer = llm.generate(question, chunks if use_context else [])
        return {
            "question": question,
            "method": method if use_context else "no_retrieval",
            "answer": answer,
            "retrieved_chunks": [
                {
                    "chunk_id": c["chunk_id"],
                    "doc_id": c["doc_id"],
                    "title": c.get("title", ""),
                    "score": c.get("score", 0.0),
                    "rank": c.get("rank", i + 1),
                }
                for i, c in enumerate(chunks)
            ],
        }
