from __future__ import annotations

from typing import Any

from src.evaluation.metrics import (
    aggregate_retrieval_metrics,
    hit_at_k,
    judge_generation,
    mrr_at_k,
    precision_at_k,
    recall_at_k,
)
from src.pipeline import RAGPipeline
from src.utils import read_jsonl, write_json


def evaluate_retrieval(
    pipeline: RAGPipeline,
    eval_path: str,
    method: str,
    k_values: list[int],
) -> dict[str, Any]:
    examples = read_jsonl(eval_path)
    answerable = [ex for ex in examples if ex["question_type"] != "unanswerable"]
    max_k = max(k_values)
    per_query = []

    for ex in answerable:
        retrieved = pipeline.retrieve(ex["question"], method=method, top_k=max_k)
        retrieved_ids = [r["chunk_id"] for r in retrieved]
        gold = ex["gold_chunk_ids"]
        row: dict[str, Any] = {
            "id": ex["id"],
            "question": ex["question"],
            "question_type": ex["question_type"],
            "gold_chunk_ids": gold,
            "retrieved_ids": retrieved_ids,
        }
        for k in k_values:
            row[f"recall@{k}"] = recall_at_k(retrieved_ids, gold, k)
            row[f"precision@{k}"] = precision_at_k(retrieved_ids, gold, k)
            row[f"mrr@{k}"] = mrr_at_k(retrieved_ids, gold, k)
            row[f"hit@{k}"] = hit_at_k(retrieved_ids, gold, k)
        per_query.append(row)

    summary = aggregate_retrieval_metrics(per_query, k_values)
    return {
        "method": method,
        "n_queries": len(answerable),
        "summary": summary,
        "per_query": per_query,
    }


def evaluate_generation(
    pipeline: RAGPipeline,
    eval_path: str,
    method: str,
    top_k: int,
) -> dict[str, Any]:
    examples = read_jsonl(eval_path)
    per_query = []

    for ex in examples:
        result = pipeline.answer(ex["question"], method=method, top_k=top_k, use_context=True)
        retrieved_ids = [c["chunk_id"] for c in result["retrieved_chunks"]]
        judgment = judge_generation(
            question_type=ex["question_type"],
            prediction=result["answer"],
            reference=ex["reference_answer"],
            retrieved_ids=retrieved_ids,
            gold_chunk_ids=ex.get("gold_chunk_ids", []),
        )
        per_query.append(
            {
                "id": ex["id"],
                "question": ex["question"],
                "question_type": ex["question_type"],
                "reference_answer": ex["reference_answer"],
                "prediction": result["answer"],
                "retrieved_ids": retrieved_ids,
                **judgment,
            }
        )

    n = max(len(per_query), 1)
    by_type: dict[str, list[dict[str, Any]]] = {}
    for row in per_query:
        by_type.setdefault(row["question_type"], []).append(row)

    type_summary = {}
    for qtype, rows in by_type.items():
        m = max(len(rows), 1)
        type_summary[qtype] = {
            "n": len(rows),
            "accuracy": sum(r["correct"] for r in rows) / m,
            "supported": sum(r["supported"] for r in rows) / m,
            "avg_token_f1": sum(r["token_f1"] for r in rows) / m,
            "dont_know_rate": sum(r["dont_know"] for r in rows) / m,
        }

    summary = {
        "accuracy": sum(r["correct"] for r in per_query) / n,
        "supported": sum(r["supported"] for r in per_query) / n,
        "avg_token_f1": sum(r["token_f1"] for r in per_query) / n,
        "dont_know_rate": sum(r["dont_know"] for r in per_query) / n,
        "by_type": type_summary,
    }
    return {"method": method, "n_queries": len(per_query), "summary": summary, "per_query": per_query}


def run_diagnostic(pipeline: RAGPipeline, diagnostic_path: str) -> dict[str, Any]:
    examples = read_jsonl(diagnostic_path)
    rows = []
    for ex in examples:
        result = pipeline.answer(ex["question"], use_context=False)
        judgment = judge_generation(
            question_type="factoid",
            prediction=result["answer"],
            reference=ex["reference_answer"],
            retrieved_ids=[],
            gold_chunk_ids=ex.get("gold_chunk_ids", []),
        )
        rows.append(
            {
                "id": ex["id"],
                "question": ex["question"],
                "reference_answer": ex["reference_answer"],
                "prediction": result["answer"],
                "correct": judgment["correct"],
                "token_f1": judgment["token_f1"],
                "dont_know": judgment["dont_know"],
            }
        )
    n = max(len(rows), 1)
    return {
        "n_queries": len(rows),
        "accuracy": sum(r["correct"] for r in rows) / n,
        "avg_token_f1": sum(r["token_f1"] for r in rows) / n,
        "dont_know_rate": sum(r["dont_know"] for r in rows) / n,
        "per_query": rows,
    }


def save_result_tables(retrieval_results: dict[str, Any], generation_results: dict[str, Any], tables_dir: str) -> None:
    rows = []
    for method, payload in retrieval_results.items():
        row = {"method": method, **payload["summary"]}
        rows.append(row)
    write_json(f"{tables_dir}/retrieval_summary.json", rows)

    gen_rows = []
    for method, payload in generation_results.items():
        gen_rows.append({"method": method, **payload["summary"]})
    write_json(f"{tables_dir}/generation_summary.json", gen_rows)
