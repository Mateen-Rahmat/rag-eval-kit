"""Embedders. ``hash`` works offline and deterministically; ``openai`` calls the API.

The hashing embedder is a bag of unigrams and bigrams hashed into a fixed-size
vector with log term frequency and L2 normalisation. It is a lexical baseline,
not a semantic model: it finds "refund" when you ask about refunds but not when
you ask about "getting my money back".
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Protocol

import numpy as np

from rek.text import tokens


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    name = "hash"

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _index(self, feature: str) -> tuple[int, float]:
        digest = hashlib.sha1(feature.encode()).digest()
        idx = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if digest[4] & 1 else -1.0
        return idx, sign

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokens(text)
            counts: dict[str, int] = {}
            for feature in toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]:
                counts[feature] = counts.get(feature, 0) + 1
            for feature, n in counts.items():
                idx, sign = self._index(feature)
                out[row, idx] += sign * (1.0 + math.log(n))
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, model: str = "text-embedding-3-small", dim: int = 1536) -> None:
        import openai

        self.client = openai.OpenAI()
        self.model = model
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return np.array([d.embedding for d in resp.data], dtype=np.float32)


def get_embedder(name: str | None = None) -> Embedder:
    name = (name or os.getenv("REK_EMBEDDER") or "hash").lower()
    if name == "hash":
        return HashingEmbedder()
    if name == "openai":
        return OpenAIEmbedder()
    raise ValueError(f"Unknown embedder {name!r}; expected hash or openai")
