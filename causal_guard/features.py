from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np


TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")


class HashingTextEncoder:
    """Deterministic lightweight text encoder for research prototyping.

    It avoids network calls and large model dependencies while preserving enough
    lexical signal for smoke tests, classical baselines, and CDEA features.
    Sentence-BERT/BGE can later replace this behind the same interface.
    """

    def __init__(self, dim: int = 128) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def encode(self, text: str | None) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        if not text:
            return vec
        for token in TOKEN_RE.findall(text.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[bucket] += sign
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def cosine(self, left: str | None, right: str | None) -> float:
        a = self.encode(left)
        b = self.encode(right)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0.0:
            return 0.0
        return float(np.dot(a, b) / denom)


class CachedTextEncoder:
    """Text encoder with an optional precomputed embedding cache.

    The cache is intentionally lightweight: it can be a JSON object mapping
    text or sha256(text) to vectors, or a JSONL file with rows containing
    ``text``/``key`` and ``embedding``. Missing entries fall back to hashing,
    which keeps CDEA usable when sentence embeddings are not precomputed yet.
    """

    def __init__(self, dim: int = 128, cache_path: str | Path | None = None) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.fallback = HashingTextEncoder(dim)
        self.cache: dict[str, np.ndarray] = {}
        if cache_path:
            self.load(cache_path)

    def load(self, cache_path: str | Path) -> None:
        path = Path(cache_path)
        if not path.exists():
            raise FileNotFoundError(f"text embedding cache not found: {path}")
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    embedding = row.get("embedding")
                    key = row.get("key") or text_cache_key(row.get("text", ""))
                    if embedding is not None:
                        self.cache[str(key)] = coerce_embedding(embedding, self.dim)
                    if row.get("text") and embedding is not None:
                        self.cache[str(row["text"])] = self.cache[str(key)]
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON embedding cache must be an object")
        for key, embedding in data.items():
            self.cache[str(key)] = coerce_embedding(embedding, self.dim)

    def encode(self, text: str | None, embedding: Iterable[float] | None = None) -> np.ndarray:
        if embedding is not None:
            return coerce_embedding(embedding, self.dim)
        if not text:
            return np.zeros(self.dim, dtype=np.float32)
        if text in self.cache:
            return self.cache[text]
        key = text_cache_key(text)
        if key in self.cache:
            return self.cache[key]
        return self.fallback.encode(text)


def text_cache_key(text: str | None) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def coerce_embedding(values: Iterable[float], dim: int) -> np.ndarray:
    vec = np.asarray(list(values), dtype=np.float32)
    if vec.shape[0] > dim:
        vec = vec[:dim]
    elif vec.shape[0] < dim:
        vec = np.pad(vec, (0, dim - vec.shape[0]))
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.astype(np.float32)


def stable_index(value: str, size: int) -> int:
    if size <= 0:
        raise ValueError("size must be positive")
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % size


def sinusoidal_time_features(value: float | int | None, dim: int = 8) -> np.ndarray:
    if dim % 2 != 0:
        raise ValueError("dim must be even")
    x = float(value or 0.0)
    feats = []
    for i in range(dim // 2):
        scale = 10000 ** (2 * i / dim)
        feats.append(math.sin(x / scale))
        feats.append(math.cos(x / scale))
    return np.asarray(feats, dtype=np.float32)


def normalize_scores(values: Iterable[float]) -> list[float]:
    values = [float(v) for v in values]
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi == lo:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]
