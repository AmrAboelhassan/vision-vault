"""Concrete encoder adapters: HF CLIP, OpenCLIP, HF SigLIP 2."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from PIL import Image

from .base import ModelSpec, VisionEncoder
from .preprocess import PreprocSpec, gpu_preprocess

_INTERP = {2: "bilinear", 3: "bicubic"}


def _hf_spec(ip, mode: str) -> PreprocSpec:
    size = ip.crop_size["height"] if mode == "short_side_crop" else ip.size["height"]
    return PreprocSpec(size=int(size), mode=mode, mean=tuple(ip.image_mean), std=tuple(ip.image_std),
                       interpolation=_INTERP.get(int(ip.resample), "bicubic"))


def _cached_safetensors(repo: str):
    """Locate a cached model.safetensors for `repo` in any snapshot of the local HF cache."""
    from pathlib import Path

    from huggingface_hub import constants

    snaps = Path(constants.HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "snapshots"
    hits = sorted(snaps.glob("*/model.safetensors")) if snaps.exists() else []
    return hits[0] if hits else None


def resolve_device(requested: str = "auto") -> str:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available.")
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _features(out) -> torch.Tensor:
    """transformers>=4.5x may return a ModelOutput instead of a tensor."""
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("pooler_output", "image_embeds", "text_embeds"):
        val = getattr(out, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    raise TypeError(f"Unexpected feature output type: {type(out)!r}")


class HFClipEncoder(VisionEncoder):
    def __init__(self, spec: ModelSpec, device: str = "auto", fp16: bool = True):
        from transformers import CLIPModel, CLIPProcessor

        self.spec = spec
        self.device = resolve_device(device)
        kw = {"revision": spec.revision} if spec.revision else {}
        try:
            self.model = CLIPModel.from_pretrained(spec.checkpoint, use_safetensors=True, **kw)
        except Exception:
            # openai/clip-vit-base-patch32 ships safetensors only on a conversion PR revision;
            # offline, transformers cannot resolve it. Load config from main + the cached file.
            st = _cached_safetensors(spec.checkpoint)
            if st is None:
                raise
            from safetensors.torch import load_file
            from transformers import CLIPConfig

            cfg = CLIPConfig.from_pretrained(spec.checkpoint, **kw)
            self.model = CLIPModel.from_pretrained(None, config=cfg, state_dict=load_file(str(st)))
        self.processor = CLIPProcessor.from_pretrained(spec.checkpoint, **kw)
        self.half = fp16 and self.device == "cuda"
        self.model = self.model.to(device=self.device, dtype=torch.float16 if self.half else torch.float32)
        self.model.eval()
        self.precision = "fp16" if self.half else "fp32"
        self.dim = int(self.model.config.projection_dim)
        self.pp = _hf_spec(self.processor.image_processor, "short_side_crop")

    @torch.inference_mode()
    def _encode_arrays_fast(self, arrs) -> np.ndarray:
        px = gpu_preprocess(arrs, self.pp, self.device, torch.float16 if self.half else torch.float32)
        return _features(self.model.get_image_features(pixel_values=px)).float().cpu().numpy()

    @torch.inference_mode()
    def _encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        px = self.processor(images=list(images), return_tensors="pt")["pixel_values"].to(self.device)
        if self.half:
            px = px.half()
        return _features(self.model.get_image_features(pixel_values=px)).float().cpu().numpy()

    @torch.inference_mode()
    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        tok = self.processor(text=list(texts), return_tensors="pt", padding=True, truncation=True).to(
            self.device
        )
        feats = self.model.get_text_features(
            input_ids=tok["input_ids"], attention_mask=tok["attention_mask"]
        )
        return _features(feats).float().cpu().numpy()


class OpenClipEncoder(VisionEncoder):
    def __init__(self, spec: ModelSpec, device: str = "auto", fp16: bool = True):
        import open_clip

        self.spec = spec
        self.device = resolve_device(device)
        model, _, preprocess = open_clip.create_model_and_transforms(
            spec.checkpoint, pretrained=spec.pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(spec.checkpoint)
        self.preprocess = preprocess
        self.half = fp16 and self.device == "cuda"
        self.model = model.to(self.device)
        if self.half:
            self.model = self.model.half()
        self.model.eval()
        self.precision = "fp16" if self.half else "fp32"
        with torch.inference_mode():
            probe = self.model.encode_text(self.tokenizer(["probe"]).to(self.device))
        self.dim = int(probe.shape[-1])
        v = self.model.visual
        size = v.image_size[0] if isinstance(v.image_size, (tuple, list)) else v.image_size
        self.pp = PreprocSpec(size=int(size), mode="short_side_crop", mean=tuple(v.image_mean),
                              std=tuple(v.image_std), interpolation="bicubic")

    @torch.inference_mode()
    def _encode_arrays_fast(self, arrs) -> np.ndarray:
        px = gpu_preprocess(arrs, self.pp, self.device, torch.float16 if self.half else torch.float32)
        return self.model.encode_image(px).float().cpu().numpy()

    @torch.inference_mode()
    def _encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        px = torch.stack([self.preprocess(im) for im in images]).to(self.device)
        if self.half:
            px = px.half()
        return self.model.encode_image(px).float().cpu().numpy()

    @torch.inference_mode()
    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode_text(self.tokenizer(list(texts)).to(self.device)).float().cpu().numpy()


class SigLIP2Encoder(VisionEncoder):
    """SigLIP 2 fixed-resolution checkpoints. Text uses max_length=64 padding as in training."""

    def __init__(self, spec: ModelSpec, device: str = "auto", fp16: bool = True):
        from transformers import AutoModel, AutoProcessor

        self.spec = spec
        self.device = resolve_device(device)
        kw = {"revision": spec.revision} if spec.revision else {}
        self.half = fp16 and self.device == "cuda"
        dtype = torch.float16 if self.half else torch.float32
        self.model = AutoModel.from_pretrained(spec.checkpoint, **kw).to(device=self.device, dtype=dtype)
        self.processor = AutoProcessor.from_pretrained(spec.checkpoint, use_fast=False, **kw)
        self.model.eval()
        self.precision = "fp16" if self.half else "fp32"
        self.dim = int(self._encode_texts(["probe"]).shape[-1])
        self.pp = _hf_spec(self.processor.image_processor, "squash")

    @torch.inference_mode()
    def _encode_arrays_fast(self, arrs) -> np.ndarray:
        px = gpu_preprocess(arrs, self.pp, self.device, torch.float16 if self.half else torch.float32)
        return _features(self.model.get_image_features(pixel_values=px)).float().cpu().numpy()

    @torch.inference_mode()
    def _encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        px = self.processor(images=list(images), return_tensors="pt")["pixel_values"].to(self.device)
        if self.half:
            px = px.half()
        return _features(self.model.get_image_features(pixel_values=px)).float().cpu().numpy()

    @torch.inference_mode()
    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        tok = self.processor(
            text=[t.lower() for t in texts],
            return_tensors="pt",
            padding="max_length",
            max_length=64,
            truncation=True,
        ).to(self.device)
        return _features(self.model.get_text_features(input_ids=tok["input_ids"])).float().cpu().numpy()
