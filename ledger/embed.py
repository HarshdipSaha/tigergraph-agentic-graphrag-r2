"""Local sentence embeddings (no key). Loaded lazily; normalised vectors so dot product = cosine similarity."""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from ledger.config import settings

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.embed_model, device="cpu")


def embed(texts: list[str], batch_size: int = 64) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    v = _model().encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(v, dtype=np.float32)


def warm() -> None:
    embed(["warm up"])
