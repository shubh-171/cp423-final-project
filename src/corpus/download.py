from __future__ import annotations

import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from src.utils import ensure_dir, read_jsonl, write_jsonl

RFC_URL = "https://www.rfc-editor.org/rfc/rfc{num}.txt"


def _http_get(url: str, retries: int = 4, sleep_seconds: float = 2.0) -> bytes | None:
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "CP423-RAG-CourseProject/1.0"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            time.sleep(sleep_seconds * (attempt + 1))
        except Exception:
            time.sleep(sleep_seconds * (attempt + 1))
    return None


def _clean_rfc_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\f", "\n")
    lines = []
    for line in text.split("\n"):
        if re.match(r"^\s*\[Page \d+\]\s*$", line):
            continue
        lines.append(line.rstrip())
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def _extract_title(text: str, rfc_num: int) -> str:
    for line in text.split("\n")[:80]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.upper().startswith("RFC ") or "Request for Comments" in stripped:
            continue
        if stripped.lower().startswith("category:") or stripped.lower().startswith("issn:"):
            continue
        if len(stripped.split()) >= 2 and len(stripped) <= 180:
            return stripped
    return f"RFC {rfc_num}"


def download_rfc_corpus(
    target_size: int,
    output_path: str | Path,
    start_rfc: int = 7200,
    end_rfc: int = 8600,
    sleep_seconds: float = 0.35,
    resume: bool = True,
) -> list[dict[str, Any]]:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    documents: list[dict[str, Any]] = []
    seen: set[str] = set()
    if resume and output_path.exists():
        documents = read_jsonl(output_path)
        seen = {d["doc_id"] for d in documents}
        print(f"Resuming RFC download with {len(documents)} documents already saved.")

    for num in range(start_rfc, end_rfc + 1):
        if len(documents) >= target_size:
            break
        doc_id = f"rfc:{num}"
        if doc_id in seen:
            continue

        payload = _http_get(RFC_URL.format(num=num))
        time.sleep(sleep_seconds)
        if payload is None:
            continue

        try:
            raw = payload.decode("utf-8", errors="ignore")
        except Exception:
            continue

        text = _clean_rfc_text(raw)
        words = text.split()
        if len(words) < 120:
            continue
        text = " ".join(words[:1800])
        title = _extract_title(raw, num)
        documents.append(
            {
                "doc_id": doc_id,
                "title": title,
                "text": text,
                "authors": ["IETF / RFC Editor"],
                "published": "",
                "source": f"https://www.rfc-editor.org/rfc/rfc{num}.txt",
                "category": "ietf-rfc",
                "rfc_number": num,
            }
        )
        seen.add(doc_id)

        if len(documents) % 20 == 0:
            write_jsonl(output_path, documents)
            print(f"Saved checkpoint: {len(documents)} RFCs")

    write_jsonl(output_path, documents)
    return documents


def download_corpus(
    source: str,
    target_size: int,
    output_path: str | Path,
) -> list[dict[str, Any]]:
    if source in {"rfc", "ietf-rfc"}:
        return download_rfc_corpus(target_size=target_size, output_path=output_path)
    raise ValueError(f"Unknown corpus source: {source}")
