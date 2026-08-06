from __future__ import annotations

import re
from typing import Any


_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+")


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = _URL_RE.sub(" ", text)
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def preprocess_documents(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for doc in documents:
        text = clean_text(doc.get("text", ""))
        title = clean_text(doc.get("title", ""))
        if len(text.split()) < 20:
            continue
        item = dict(doc)
        item["title"] = title
        item["text"] = text
        cleaned.append(item)
    return cleaned
