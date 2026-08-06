#!/usr/bin/env python
"""Interactive demo for the RAG system."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import RAGPipeline
from src.utils import load_config, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--method", choices=["bm25", "dense"], default="dense")
    parser.add_argument("--question", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])
    pipeline = RAGPipeline(config)
    pipeline.build_corpus(force=False)
    pipeline.build_indexes(force=False)
    pipeline.load_llm()

    if args.question:
        result = pipeline.answer(args.question, method=args.method)
        print("Answer:", result["answer"])
        print("Retrieved:")
        for chunk in result["retrieved_chunks"]:
            print(f"  [{chunk['rank']}] {chunk['chunk_id']} score={chunk['score']:.4f} :: {chunk['title'][:80]}")
        return

    print("RAG demo. Type a question (or 'quit'). Method:", args.method)
    while True:
        question = input("> ").strip()
        if not question or question.lower() in {"quit", "exit", "q"}:
            break
        result = pipeline.answer(question, method=args.method)
        print("\nAnswer:", result["answer"])
        print("Retrieved chunks:")
        for chunk in result["retrieved_chunks"]:
            print(f"  [{chunk['rank']}] {chunk['chunk_id']} ({chunk['title'][:70]})")
        print()


if __name__ == "__main__":
    main()
