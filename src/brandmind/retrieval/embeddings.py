"""Local CPU embeddings and optional local cross-encoder reranker via fastembed."""

from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache
from typing import Protocol

from brandmind.config import get_settings

TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str]) -> list[float]: ...


class FastEmbedder:
    """Local CPU embeddings powered by fastembed."""

    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vec.tolist() for vec in self._model.embed(texts)]


class DeterministicHashEmbedder:
    """Lightweight deterministic embedder for isolated unit tests."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            tokens = TOKEN_RE.findall((text or "").lower())
            vec = [0.0] * self.dim
            grams = tokens + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
            for gram in grams:
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "big") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign * (1.3 if "_" in gram else 1.0)
            norm = math.sqrt(sum(v * v for v in vec))
            out.append([v / norm for v in vec] if norm else vec)
        return out


class FastCrossEncoderReranker:
    """Local CPU cross-encoder reranker powered by fastembed."""

    def __init__(self, model_name: str) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name)

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        return [float(score) for score in self._model.rerank(query, documents)]


class LexicalFallbackReranker:
    """Deterministic token-overlap cross-scorer used when fastembed cross-encoder is bypassed in tests."""

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        q_tokens = set(TOKEN_RE.findall(query.lower()))
        if not q_tokens:
            return [0.0] * len(documents)
        scores: list[float] = []
        for doc in documents:
            d_tokens = set(TOKEN_RE.findall(doc.lower()))
            scores.append(len(q_tokens & d_tokens) / len(q_tokens))
        return scores


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    settings = get_settings()
    if settings.use_hash_embedder:
        return DeterministicHashEmbedder(dim=settings.embedding_dim)
    return FastEmbedder(model_name=settings.embedding_model)


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    settings = get_settings()
    if settings.use_hash_embedder:
        return LexicalFallbackReranker()
    return FastCrossEncoderReranker(model_name=settings.reranker_model)
