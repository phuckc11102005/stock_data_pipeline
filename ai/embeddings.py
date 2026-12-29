"""Provider-agnostic embedding client (Gemini, OpenAI, and deterministic local fallback)."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import structlog

from config.settings import settings

logger = structlog.get_logger(__name__)

_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹ_]+", re.UNICODE)


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    dim: int

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for a batch of documents."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding vector for a single search query."""
        ...


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def _fit_dimension(vec: list[float], target_dim: int) -> list[float]:
    """Ensure vector matches the pgvector column dimension."""
    if len(vec) == target_dim:
        return _normalize(vec)
    if len(vec) > target_dim:
        return _normalize(vec[:target_dim])
    return _normalize(vec + [0.0] * (target_dim - len(vec)))


class LocalHashEmbedder:
    """Deterministic feature-hashing embedder for offline testing and fallback.

    Maps unigrams and character trigrams into a fixed-length L2-normalized vector
    so cosine similarity works without external API keys.
    """

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec

        features: list[str] = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append(f"c:{tok[i : i + 3]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "big")
            idx = val % self.dim
            sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
            vec[idx] += sign

        return _normalize(vec)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class EmbeddingClient:
    """Facade selecting Gemini, OpenAI, or local hash embeddings based on config."""

    def __init__(
        self,
        provider: str | None = None,
        dim: int | None = None,
    ) -> None:
        self.provider = (provider or settings.llm_provider).lower()
        self.dim = dim or settings.embedding_dim
        self._fallback = LocalHashEmbedder(dim=self.dim)
        self._backend = self._init_backend()

    def _init_backend(self) -> object | None:
        if self.provider == "gemini" and settings.gemini_api_key:
            try:
                from langchain_google_genai import GoogleGenerativeAIEmbeddings

                return GoogleGenerativeAIEmbeddings(
                    model=settings.gemini_embedding_model,
                    google_api_key=settings.gemini_api_key,
                )
            except Exception as exc:  # pragma: no cover - optional runtime error
                logger.warning("gemini_embedding_init_failed", error=str(exc))

        if self.provider == "openai" and settings.openai_api_key:
            try:
                from langchain_openai import OpenAIEmbeddings

                return OpenAIEmbeddings(
                    model=settings.openai_embedding_model,
                    api_key=settings.openai_api_key,
                    dimensions=self.dim,
                )
            except Exception as exc:  # pragma: no cover - optional runtime error
                logger.warning("openai_embedding_init_failed", error=str(exc))

        logger.info(
            "using_local_hash_embedder",
            provider=self.provider,
            reason="api_key_missing_or_offline",
        )
        return None

    @property
    def is_remote(self) -> bool:
        """Return True if a remote LLM embedding provider is active."""
        return self._backend is not None

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents, falling back to local hashing on error."""
        if not texts:
            return []
        if self._backend is not None:
            try:
                raw_vecs = self._backend.embed_documents(texts)  # type: ignore[attr-defined]
                return [_fit_dimension(list(v), self.dim) for v in raw_vecs]
            except Exception as exc:
                logger.warning("remote_embed_texts_failed", error=str(exc))
        return self._fallback.embed_texts(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query, falling back to local hashing on error."""
        if self._backend is not None:
            try:
                raw_vec = self._backend.embed_query(text)  # type: ignore[attr-defined]
                return _fit_dimension(list(raw_vec), self.dim)
            except Exception as exc:
                logger.warning("remote_embed_query_failed", error=str(exc))
        return self._fallback.embed_query(text)
