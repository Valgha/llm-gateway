"""Text embedders for the semantic cache."""

from __future__ import annotations

import itertools
import re
import zlib
from typing import Protocol

import numpy as np

from gateway.providers.openai import OpenAIProvider

_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 matrix of L2-normalised vectors."""
        ...


def _normalise(rows: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalised: np.ndarray = (rows / norms).astype(np.float32)
    return normalised


class HashingEmbedder:
    """Dependency-free lexical embedder (signed feature hashing of words + char n-grams).

    It catches near-duplicates (casing, punctuation, filler words, small rewordings) with no
    network call and ~50µs of CPU. It does *not* understand paraphrases with no word overlap;
    use :class:`OpenAIEmbedder` for that. The benchmark quantifies the difference.
    """

    def __init__(self, dim: int = 2048, ngram_range: tuple[int, int] = (3, 5)) -> None:
        self.dim = dim
        self.ngram_range = ngram_range

    def _features(self, text: str) -> list[tuple[str, float]]:
        words = _TOKEN.findall(text.lower())
        features: list[tuple[str, float]] = [(f"w:{w}", 1.0) for w in words]
        features += [(f"b:{a}_{b}", 1.0) for a, b in itertools.pairwise(words)]
        joined = " ".join(words)
        lo, hi = self.ngram_range
        for n in range(lo, hi + 1):
            features += [(f"c:{joined[i : i + n]}", 0.5) for i in range(len(joined) - n + 1)]
        return features

    def embed_sync(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, weight in self._features(text):
                h = zlib.crc32(feature.encode())
                sign = 1.0 if h & 0x80000000 else -1.0
                out[row, h % self.dim] += sign * weight
        return _normalise(out)

    async def embed(self, texts: list[str]) -> np.ndarray:
        return self.embed_sync(texts)


class OpenAIEmbedder:
    def __init__(self, provider: OpenAIProvider, model: str) -> None:
        self._provider = provider
        self._model = model

    async def embed(self, texts: list[str]) -> np.ndarray:
        vectors = await self._provider.embed(texts, self._model)
        return _normalise(np.asarray(vectors, dtype=np.float32))
