"""GPU image preprocessing that mirrors each model's native processor.

The native HF/open_clip processors run per image on the CPU with PIL and became the
indexing bottleneck (GPU idle). This path uploads uint8 frames once and does
resize -> crop -> normalise on the device. Output agreement with the native
processors is measured (benchmarks: B06 'preprocess' arm) before it is enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PreprocSpec:
    size: int
    mode: str  # "short_side_crop" (CLIP family) | "squash" (SigLIP)
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    interpolation: str = "bicubic"


def gpu_preprocess(arrs: Sequence[np.ndarray], spec: PreprocSpec, device: str, dtype: torch.dtype) -> torch.Tensor:
    out = []
    mean = torch.tensor(spec.mean, device=device).view(3, 1, 1)
    std = torch.tensor(spec.std, device=device).view(3, 1, 1)
    for a in arrs:
        x = torch.from_numpy(np.array(a, dtype=np.uint8, copy=True)).to(device, non_blocking=True)
        x = x.permute(2, 0, 1).unsqueeze(0).float()  # 1,3,H,W in [0,255]
        h, w = x.shape[-2:]
        if spec.mode == "squash":
            nh, nw = spec.size, spec.size
        else:
            s = spec.size / min(h, w)
            nh, nw = max(spec.size, round(h * s)), max(spec.size, round(w * s))
        x = F.interpolate(x, size=(nh, nw), mode=spec.interpolation, align_corners=False, antialias=True)
        if spec.mode != "squash":
            top = (nh - spec.size) // 2
            left = (nw - spec.size) // 2
            x = x[..., top : top + spec.size, left : left + spec.size]
        x = (x.clamp(0, 255).round() / 255.0)[0]  # PIL resizes in uint8: match its rounding
        out.append((x - mean) / std)
    return torch.stack(out).to(dtype)
