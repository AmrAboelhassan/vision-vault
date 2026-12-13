"""Deterministic stand-in encoder: embeds images by mean colour, text by colour words."""

from __future__ import annotations

import numpy as np

from vision_vault.models.base import ModelSpec, VisionEncoder

FAKE_SPEC = ModelSpec(key="fake-color", family="fake", checkpoint="fake", pretrained=None, revision=None,
                      license="n/a", default_threshold=0.9)

WORDS = {"red": [1, 0, 0], "green": [0, 1, 0], "blue": [0, 0, 1]}


class FakeColorEncoder(VisionEncoder):
    def __init__(self):
        self.spec = FAKE_SPEC
        self.dim = 4
        self.device = "cpu"
        self.precision = "fp32"
        self.calls = 0

    def _encode_images(self, images):
        self.calls += 1
        out = []
        for im in images:
            a = np.asarray(im, dtype=np.float32).reshape(-1, 3).mean(0) / 255.0
            a = np.maximum(a - a.mean() * 0.8, 0)  # emphasise dominant channel
            out.append([*a, 0.05])
        return np.array(out, np.float32)

    def _encode_texts(self, texts):
        out = []
        for t in texts:
            v = [0.0, 0.0, 0.0, 0.05]
            for w, c in WORDS.items():
                if w in t.lower():
                    v[:3] = c
            out.append(v)
        return np.array(out, np.float32)


class FakeRuntime:
    def __init__(self):
        import threading

        self.enc = FakeColorEncoder()
        self.infer_lock = threading.Lock()
        self._loaded = []

    def get(self, key):
        if key not in self._loaded:
            self._loaded.append(key)
        return self.enc

    def loaded(self):
        return list(self._loaded)
