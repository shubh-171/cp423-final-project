from __future__ import annotations

from typing import Any


def _split_words(text: str) -> list[str]:
    return text.split()


def chunk_documents(
    documents: list[dict[str, Any]],
    max_tokens: int = 180,
    overlap_tokens: int = 30,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for doc in documents:
        body = f"{doc['title']}. {doc['text']}".strip()
        words = _split_words(body)
        if not words:
            continue

        if len(words) <= max_tokens:
            spans = [(0, len(words))]
        else:
            step = max(1, max_tokens - overlap_tokens)
            spans = []
            start = 0
            while start < len(words):
                end = min(len(words), start + max_tokens)
                spans.append((start, end))
                if end >= len(words):
                    break
                start += step

        for idx, (start, end) in enumerate(spans):
            chunk_text = " ".join(words[start:end])
            chunks.append(
                {
                    "chunk_id": f"{doc['doc_id']}::chunk-{idx}",
                    "doc_id": doc["doc_id"],
                    "chunk_index": idx,
                    "title": doc.get("title", ""),
                    "text": chunk_text,
                    "authors": doc.get("authors", []),
                    "published": doc.get("published", ""),
                    "source": doc.get("source", ""),
                    "category": doc.get("category", ""),
                }
            )
    return chunks
