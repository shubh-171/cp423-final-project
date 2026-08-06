from __future__ import annotations

import re
from typing import Any


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top = set(retrieved_ids[:k])
    hits = sum(1 for rid in relevant_ids if rid in top)
    return hits / len(relevant_ids)


def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    relevant = set(relevant_ids)
    hits = sum(1 for rid in top if rid in relevant)
    return hits / len(top)


def mrr_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    relevant = set(relevant_ids)
    for rank, rid in enumerate(retrieved_ids[:k], start=1):
        if rid in relevant:
            return 1.0 / rank
    return 0.0


def hit_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top = set(retrieved_ids[:k])
    return 1.0 if any(rid in top for rid in relevant_ids) else 0.0


def aggregate_retrieval_metrics(
    per_query: list[dict[str, Any]],
    k_values: list[int],
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    n = max(len(per_query), 1)
    for k in k_values:
        metrics[f"recall@{k}"] = sum(row[f"recall@{k}"] for row in per_query) / n
        metrics[f"precision@{k}"] = sum(row[f"precision@{k}"] for row in per_query) / n
        metrics[f"mrr@{k}"] = sum(row[f"mrr@{k}"] for row in per_query) / n
        metrics[f"hit@{k}"] = sum(row[f"hit@{k}"] for row in per_query) / n
    return metrics


_CITATION_RE = re.compile(r"\[([^\[\]]+?::chunk-\d+)\]")


def extract_citations(answer: str) -> list[str]:
    return _CITATION_RE.findall(answer or "")


def strip_citations(text: str) -> str:
    return _CITATION_RE.sub(" ", text or "")


def normalize_answer(text: str) -> str:
    text = strip_citations(text)
    text = text.strip().lower()
    text = re.sub(r"[\"'`]", "", text)
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_dont_know(answer: str) -> bool:
    norm = normalize_answer(answer)
    if not norm:
        return False
    if norm.startswith("i don t know") or norm.startswith("i dont know"):
        return True
    return norm in {
        "i don t know.",
        "i dont know.",
        "unknown",
        "not enough information",
    }


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common: dict[str, int] = {}
    for tok in pred_tokens:
        common[tok] = common.get(tok, 0) + 1
    overlap = 0
    for tok in ref_tokens:
        if common.get(tok, 0) > 0:
            overlap += 1
            common[tok] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def _content_match(prediction: str, reference: str, min_coverage: float = 0.55) -> bool:
    pred = normalize_answer(prediction)
    ref = normalize_answer(reference)
    if not pred or not ref:
        return False
    if pred in ref or ref in pred:
        return True
    stop = {
        "a", "an", "the", "of", "for", "to", "in", "on", "and", "or", "as",
        "is", "are", "its", "this", "that", "with", "by", "from",
        "rfc", "covers", "defines", "document", "using",
    }
    ref_tokens = [t for t in ref.split() if t not in stop]
    if not ref_tokens:
        return False
    pred_tokens = set(pred.split())
    coverage = sum(1 for t in ref_tokens if t in pred_tokens) / len(ref_tokens)
    return coverage >= min_coverage


def judge_generation(
    question_type: str,
    prediction: str,
    reference: str,
    retrieved_ids: list[str],
    gold_chunk_ids: list[str],
) -> dict[str, Any]:
    dont_know = is_dont_know(prediction)
    citations = extract_citations(prediction)
    retrieved_set = set(retrieved_ids)
    cited_in_retrieved = [c for c in citations if c in retrieved_set]
    gold_hit = any(cid in retrieved_set for cid in gold_chunk_ids)

    if question_type == "unanswerable":
        correct = dont_know
        supported = dont_know
        f1 = 1.0 if dont_know else 0.0
    else:
        f1 = 0.0 if dont_know else token_f1(prediction, reference)
        ref_len = len(normalize_answer(reference).split())
        if dont_know:
            correct = False
        elif ref_len <= 6:
            # Short answers need a real match; low F1 alone was accepting wrong guesses.
            correct = f1 >= 0.45 or _content_match(prediction, reference, min_coverage=0.70)
        else:
            correct = f1 >= 0.40 or (
                f1 >= 0.25 and _content_match(prediction, reference, min_coverage=0.75)
            )
        supported = correct and (len(cited_in_retrieved) > 0 or gold_hit)

    return {
        "correct": bool(correct),
        "supported": bool(supported),
        "dont_know": dont_know,
        "token_f1": float(f1),
        "citations": citations,
        "cited_in_retrieved": cited_in_retrieved,
        "gold_in_retrieved": gold_hit,
    }
