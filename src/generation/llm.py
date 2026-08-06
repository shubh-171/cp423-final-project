from __future__ import annotations

import re
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# RAG answers must stay grounded in retrieved chunks.
RAG_SYSTEM_PROMPT = (
    "You answer questions using ONLY the provided Context. "
    "Include one inline citation with a chunk id from Context, like [rfc:7200::chunk-0]. "
    "If Context does not clearly contain the answer, reply exactly: I don't know"
)

# No-context diagnostic uses a different prompt so the model can try parametric knowledge.
# Using the RAG prompt here would force "I don't know" and make the diagnostic useless.
NO_CONTEXT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question from your own knowledge if you can. "
    "If you are not sure, reply exactly: I don't know"
)


def _truncate(text: str, max_chars: int) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def format_context(chunks: list[dict[str, Any]], max_chars_per_chunk: int = 900) -> str:
    blocks = []
    for chunk in chunks:
        blocks.append(
            f"[{chunk['chunk_id']}]\n"
            f"Title: {chunk.get('title', '')}\n"
            f"Text: {_truncate(chunk.get('text', ''), max_chars_per_chunk)}"
        )
    return "\n\n".join(blocks)


def context_covers_question(question: str, chunks: list[dict[str, Any]]) -> bool:
    if not chunks:
        return False
    blob = " ".join(
        f"{c.get('doc_id', '')} {c.get('title', '')} {c.get('text', '')}".lower()
        for c in chunks
    )
    rfc_nums = re.findall(r"rfc\s*(\d+)", question.lower())
    if not rfc_nums:
        return True
    return any(f"rfc:{n}" in blob or f"rfc {n}" in blob for n in rfc_nums)


def build_messages(
    question: str,
    chunks: list[dict[str, Any]],
    max_chars_per_chunk: int = 900,
) -> list[dict[str, str]]:
    if chunks:
        context = format_context(chunks, max_chars_per_chunk=max_chars_per_chunk)
        user = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Rules:\n"
            "- Use only the Context above.\n"
            "- Give a short answer and cite one real chunk id from Context in square brackets.\n"
            "- If the Context is missing the answer, output exactly: I don't know\n"
            "- Never invent facts, RFC numbers, ports, or organizations that are not in Context."
        )
        system = RAG_SYSTEM_PROMPT
    else:
        user = (
            "No retrieved context is available.\n\n"
            f"Question: {question}\n\n"
            "Answer from your own knowledge if you are confident. "
            "If you are not sure, reply exactly: I don't know"
        )
        system = NO_CONTEXT_SYSTEM_PROMPT
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


class LocalLLM:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        max_chars_per_chunk: int = 900,
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.max_chars_per_chunk = max_chars_per_chunk
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
        )
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        self.model.eval()
        if hasattr(self.model, "generation_config") and self.model.generation_config is not None:
            self.model.generation_config.temperature = None
            self.model.generation_config.top_p = None
            self.model.generation_config.top_k = None

    def generate(self, question: str, chunks: list[dict[str, Any]] | None = None) -> str:
        chunks = chunks or []
        if chunks and not context_covers_question(question, chunks):
            return "I don't know"

        messages = build_messages(
            question,
            chunks,
            max_chars_per_chunk=self.max_chars_per_chunk,
        )
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        do_sample = self.temperature is not None and float(self.temperature) > 0.0
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            generate_kwargs["temperature"] = float(self.temperature)
            generate_kwargs["top_p"] = float(self.top_p)

        torch.manual_seed(self.seed)
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **generate_kwargs)

        generated = output_ids[0, inputs["input_ids"].shape[-1] :]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return text
