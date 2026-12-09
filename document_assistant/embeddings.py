"""Embeddings: a deterministic local hashing embedder, plus an optional
OpenAI-compatible embedder used only when ``OPENAI_API_KEY`` is set.

The local embedder is a hashed bag-of-words (unigrams + bigrams) model:
tokens are hashed into a fixed-dimension vector and L2-normalised. It is
not a neural model — it needs no downloads, no API key and no third-party
packages, and it gives stable, reproducible similarity scores, which makes
it ideal for demos, tests and offline development. Swap in the
OpenAI-compatible embedder (or any other provider) for production-quality
semantic quality.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class HashingEmbedder:
    """Deterministic hashed bag-of-words embedder (default, offline)."""

    name = "local-hashing"

    def __init__(self, dimension: int = 256):
        self.dimension = dimension

    def _index_and_sign(self, token: str) -> tuple[int, float]:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % self.dimension
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        return idx, sign

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = tokenize(text)
        features = list(tokens)
        features += [f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            idx, sign = self._index_and_sign(feat)
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm:
            vec = [v / norm for v in vec]
        return vec

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class OpenAICompatibleEmbedder:
    """Optional embedder for any OpenAI-compatible /embeddings endpoint.

    Only constructed when an API key is configured. Uses urllib from the
    standard library, so it still adds no required dependency.
    """

    name = "openai-compatible"

    def __init__(self, api_key: str, model: str = "text-embedding-3-small",
                 base_url: str = "https://api.openai.com/v1"):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        payload = json.dumps({"model": self.model, "input": texts}).encode()
        req = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - fixed provider URL
            data = json.loads(resp.read().decode("utf-8"))
        return [item["embedding"] for item in sorted(data["data"], key=lambda d: d["index"])]


def get_embedder() -> HashingEmbedder | OpenAICompatibleEmbedder:
    """Return the OpenAI-compatible embedder if configured, else local."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        return OpenAICompatibleEmbedder(
            api_key=api_key,
            model=os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
    return HashingEmbedder()
