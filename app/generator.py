"""LLM answer generation with source citations. Supports Ollama (local) and Anthropic."""
from __future__ import annotations

import os

import requests

from .ingest import Chunk

SYSTEM_PROMPT = (
    "You answer questions using ONLY the provided context passages. "
    "Cite sources inline as [1], [2] matching the passage numbers. "
    "If the context does not contain the answer, say you don't know. Do not invent facts."
)


def build_prompt(question: str, contexts: list[Chunk]) -> str:
    blocks = []
    for i, c in enumerate(contexts, 1):
        loc = f"{c.source}" + (f", page {c.page}" if c.page else "")
        blocks.append(f"[{i}] ({loc})\n{c.text}")
    return "Context:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"


def generate(question: str, contexts: list[Chunk], provider: str | None = None) -> str:
    provider = provider or os.getenv("LLM_PROVIDER", "ollama")
    prompt = build_prompt(question, contexts)

    if provider == "ollama":
        resp = requests.post(
            os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate"),
            json={
                "model": os.getenv("OLLAMA_MODEL", "llama3"),
                "system": SYSTEM_PROMPT,
                "prompt": prompt,
                "stream": False,
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["response"].strip()

    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        msg = client.messages.create(
            model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
            max_tokens=700,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text.strip()

    if provider == "none":  # retrieval-only mode, useful for testing/evaluation
        return "\n\n".join(c.text for c in contexts)

    raise ValueError(f"Unknown LLM provider: {provider}")
