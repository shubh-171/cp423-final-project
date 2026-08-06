#!/usr/bin/env python
"""Single entry point that reproduces all experimental results and tables."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.evaluation.run_eval import (
    evaluate_generation,
    evaluate_retrieval,
    run_diagnostic,
    save_result_tables,
)
from src.pipeline import RAGPipeline
from src.utils import ensure_dir, load_config, set_seed, write_json


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    flat_rows = []
    keys: list[str] = []
    for row in rows:
        flat = {k: v for k, v in row.items() if not isinstance(v, dict)}
        flat_rows.append(flat)
        for k in flat:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(flat_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all RAG project experiments.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force-corpus", action="store_true")
    parser.add_argument("--force-indexes", action="store_true")
    parser.add_argument("--skip-generation", action="store_true", help="Skip LLM generation steps.")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])
    results_dir = ensure_dir(config["paths"]["results_dir"])
    tables_dir = ensure_dir(config["paths"]["tables_dir"])

    print("==> Building corpus")
    pipeline = RAGPipeline(config)
    chunks = pipeline.build_corpus(force=args.force_corpus)
    print(f"Corpus chunks: {len(chunks)}")

    print("==> Building retrieval indexes")
    pipeline.build_indexes(force=args.force_indexes)

    retrieval_results = {}
    for method in ("bm25", "dense"):
        print(f"==> Evaluating retrieval ({method})")
        retrieval_results[method] = evaluate_retrieval(
            pipeline,
            eval_path=config["evaluation"]["path"],
            method=method,
            k_values=config["evaluation"]["k_values"],
        )
        write_json(results_dir / f"retrieval_{method}.json", retrieval_results[method])

    generation_results = {}
    diagnostic = None
    if not args.skip_generation:
        print("==> Loading local LLM")
        pipeline.load_llm()

        print("==> Running no-context diagnostic")
        diagnostic = run_diagnostic(pipeline, config["evaluation"]["diagnostic_path"])
        write_json(results_dir / "diagnostic.json", diagnostic)

        for method in ("bm25", "dense"):
            print(f"==> Evaluating generation ({method})")
            generation_results[method] = evaluate_generation(
                pipeline,
                eval_path=config["evaluation"]["path"],
                method=method,
                top_k=config["generation"]["context_chunks"],
            )
            write_json(results_dir / f"generation_{method}.json", generation_results[method])
    else:
        print("==> Skipping generation/diagnostic (--skip-generation)")

    save_result_tables(retrieval_results, generation_results, str(tables_dir))
    _write_csv(
        tables_dir / "retrieval_summary.csv",
        [{"method": m, **retrieval_results[m]["summary"]} for m in retrieval_results],
    )
    if generation_results:
        _write_csv(
            tables_dir / "generation_summary.csv",
            [
                {
                    "method": m,
                    "accuracy": generation_results[m]["summary"]["accuracy"],
                    "supported": generation_results[m]["summary"]["supported"],
                    "avg_token_f1": generation_results[m]["summary"]["avg_token_f1"],
                    "dont_know_rate": generation_results[m]["summary"]["dont_know_rate"],
                }
                for m in generation_results
            ],
        )

    overview = {
        "seed": config["seed"],
        "corpus_category": config["corpus"]["category"],
        "n_chunks": len(chunks),
        "embedding_model": config["retrieval"]["dense"]["model_name"],
        "llm": config["generation"]["model_name"],
        "retrieval": {m: retrieval_results[m]["summary"] for m in retrieval_results},
        "generation": {m: generation_results[m]["summary"] for m in generation_results},
        "diagnostic": None
        if diagnostic is None
        else {
            "accuracy": diagnostic["accuracy"],
            "avg_token_f1": diagnostic["avg_token_f1"],
            "dont_know_rate": diagnostic["dont_know_rate"],
        },
    }
    write_json(results_dir / "overview.json", overview)
    print("==> Done. Results written to", results_dir)


if __name__ == "__main__":
    main()
