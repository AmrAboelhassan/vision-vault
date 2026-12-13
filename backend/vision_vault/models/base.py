"""Shared vision-language encoder interface.

Every adapter returns float32, L2-normalised row vectors, so the inner product
equals cosine similarity. The vector store is configured with the cosine metric
explicitly. Scores are raw cosine similarities: they are relevance scores, not
probabilities.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ModelSpec:
    key: str  # stable key used in collection names and configs
    family: str  # hf-clip | open-clip | hf-siglip2
    checkpoint: str  # HF repo or open_clip arch
    pretrained: str | None  # open_clip pretrained tag
    revision: str | None  # pinned HF revision (commit) when known
    license: str
    default_threshold: float  # dev-tuned TEXT acceptance threshold (cosine, not a probability)
    notes: str = ""
    image_threshold: float | None = None  # dev-tuned IMAGE-query threshold; None -> default_threshold
    extend_margin: float = 0.0  # hysteresis margin for segment extension (dev-tuned)

    def threshold_for(self, mode: str) -> float:
        if mode == "image" and self.image_threshold is not None:
            return self.image_threshold
        return self.default_threshold


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, eps)).astype(np.float32)


class VisionEncoder(ABC):
    spec: ModelSpec
    dim: int
    device: str
    precision: str

    @abstractmethod
    def _encode_images(self, images: Sequence[Image.Image]) -> np.ndarray: ...

    @abstractmethod
    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = []
        for i in range(0, len(images), batch_size):
            batch = [im.convert("RGB") for im in images[i : i + batch_size]]
            out.append(self._encode_images(batch))
        return l2_normalize(np.concatenate(out, axis=0))

    fast_preprocess: bool = False

    def _encode_arrays_fast(self, arrs: Sequence[np.ndarray]) -> np.ndarray:  # pragma: no cover - adapters
        raise NotImplementedError

    def encode_arrays(self, arrs: Sequence[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """Encode uint8 RGB frames. Uses on-device preprocessing when enabled and
        supported, otherwise the model's native (PIL) processor."""
        if not len(arrs):
            return np.zeros((0, self.dim), dtype=np.float32)
        if not self.fast_preprocess:
            return self.encode_images([Image.fromarray(a) for a in arrs], batch_size=batch_size)
        out = [self._encode_arrays_fast(arrs[i : i + batch_size]) for i in range(0, len(arrs), batch_size)]
        return l2_normalize(np.concatenate(out, axis=0))

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        cleaned = [t.strip() for t in texts]
        if any(not t for t in cleaned):
            raise ValueError("Text query must not be empty.")
        return l2_normalize(self._encode_texts(cleaned))

    def describe(self) -> dict:
        return {
            "model_key": self.spec.key,
            "family": self.spec.family,
            "checkpoint": self.spec.checkpoint,
            "pretrained": self.spec.pretrained,
            "revision": self.spec.revision,
            "dim": self.dim,
            "device": self.device,
            "precision": self.precision,
            "preprocess": "gpu" if self.fast_preprocess else "native",
            "normalization": "l2",
            "metric": "cosine",
        }
