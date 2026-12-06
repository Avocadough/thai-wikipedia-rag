"""Pluggable embedding and chat model factories."""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any

from langchain_core.embeddings import Embeddings

from src.config import Settings

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[ก-๙]+")


class DeterministicFakeEmbeddings(Embeddings):
    """Fast deterministic n-gram hash embeddings for unit tests (no network/GPU)."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        lowered = (text or "").lower()
        features: list[str] = []
        for span in _TOKEN_RE.findall(lowered):
            features.append(span)
            if len(span) >= 3:
                for i in range(len(span) - 2):
                    features.append(span[i : i + 3])
        if not features:
            features = [lowered or "_empty_"]
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_embeddings(settings: Settings) -> Embeddings:
    """Return configured LangChain Embeddings instance."""
    if settings.embedding_mode == "fake":
        return DeterministicFakeEmbeddings(dim=64)
    if settings.embedding_mode == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=settings.embedding_model,
            base_url=settings.ollama_base_url,
        )
    raise ValueError(f"Unsupported EMBEDDING_MODE: {settings.embedding_mode}")


def get_chat_model(settings: Settings) -> Any | None:
    """Return configured ChatOllama instance or None in mock mode."""
    if settings.llm_mode == "mock":
        return None
    if settings.llm_mode == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            temperature=0.0,
        )
    raise ValueError(f"Unsupported LLM_MODE: {settings.llm_mode}")
