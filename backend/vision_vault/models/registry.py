"""Model registry and a process-wide, thread-safe model runtime cache."""

from __future__ import annotations

import threading

from .base import ModelSpec, VisionEncoder

# default_threshold values are cosine-similarity acceptance thresholds tuned on the
# development split only (benchmarks/reports/thresholds_dev.json, Youden J on the per-query
# max score; B03 dev, fixed 1 s sampling). extend_margin comes from the dev hysteresis sweep.
# They are NOT probabilities.
MODEL_SPECS: dict[str, ModelSpec] = {
    "clip-vit-b32": ModelSpec(
        key="clip-vit-b32",
        family="hf-clip",
        checkpoint="openai/clip-vit-base-patch32",
        pretrained=None,
        revision=None,
        license="MIT (OpenAI CLIP)",
        default_threshold=0.2919,
        image_threshold=0.9119,
        extend_margin=0.08,
        notes="Original Vision Vault model (frozen baseline).",
    ),
    "openclip-vit-b32-laion2b": ModelSpec(
        key="openclip-vit-b32-laion2b",
        family="open-clip",
        checkpoint="ViT-B-32",
        pretrained="laion2b_s34b_b79k",
        revision=None,
        license="MIT (open_clip code and LAION-2B weights)",
        default_threshold=0.2881,
        image_threshold=0.8172,
        extend_margin=0.08,
    ),
    "siglip2-base-p16-224": ModelSpec(
        key="siglip2-base-p16-224",
        family="hf-siglip2",
        checkpoint="google/siglip2-base-patch16-224",
        pretrained=None,
        revision="75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
        license="Apache-2.0",
        default_threshold=0.1266,
        image_threshold=0.906,
        extend_margin=0.02,
        notes="Default model: best dev retrieval quality (B03).",
    ),
}


def get_spec(key: str) -> ModelSpec:
    try:
        return MODEL_SPECS[key]
    except KeyError as exc:
        raise ValueError(f"Unknown model '{key}'. Known: {sorted(MODEL_SPECS)}") from exc


def build_encoder(key: str, device: str = "auto", fp16: bool = True) -> VisionEncoder:
    from .adapters import HFClipEncoder, OpenClipEncoder, SigLIP2Encoder

    spec = get_spec(key)
    cls = {"hf-clip": HFClipEncoder, "open-clip": OpenClipEncoder, "hf-siglip2": SigLIP2Encoder}[
        spec.family
    ]
    return cls(spec, device=device, fp16=fp16)


class ModelRuntime:
    """Loads each model once per process and serialises GPU inference."""

    def __init__(self, device: str = "auto", preprocess: str = "native"):
        self.device = device
        self.preprocess = preprocess
        self._models: dict[str, VisionEncoder] = {}
        self._load_lock = threading.Lock()
        self.infer_lock = threading.Lock()

    def get(self, key: str) -> VisionEncoder:
        with self._load_lock:
            if key not in self._models:
                enc = build_encoder(key, device=self.device)
                enc.fast_preprocess = self.preprocess == "gpu" and enc.device == "cuda"
                self._models[key] = enc
            return self._models[key]

    def loaded(self) -> list[str]:
        return list(self._models)
