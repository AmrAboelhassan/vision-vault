"""Central configuration. All paths can be overridden by environment variables.

VV_DATA_DIR   root for generated data (SQLite, Chroma, thumbnails, uploads)
VV_MODEL      default model key (see vision_vault.models.registry)
VV_DEVICE     auto | cuda | cpu
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Sampling / dedup / index schema versions are stored with every index generation
# so incompatible embeddings are never mixed.
INDEX_SCHEMA_VERSION = 2

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_UPLOAD_BYTES = int(os.environ.get("VV_MAX_UPLOAD_MB", "2048")) * 1024 * 1024
MAX_QUERY_IMAGE_BYTES = 15 * 1024 * 1024


@dataclass(frozen=True)
class SamplingConfig:
    """Hybrid periodic + visual-change sampling (see vision_vault.video.sampling)."""

    strategy: str = "fixed"  # fixed | hybrid (default chosen from B04/B05 dev results)
    interval_s: float = 1.0  # periodic base interval (fixed) / max gap (hybrid)
    min_gap_s: float = 0.25  # hybrid: never sample two frames closer than this
    change_threshold: float = 0.35  # hybrid: HSV-histogram Bhattacharyya distance
    dedup: bool = True
    dedup_hamming: int = 4  # pHash bits (of 64); conservative
    max_dedup_span_s: float = 4.0  # never let one kept frame stand in for more than this

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class RetrievalConfig:
    candidate_k: int = 300
    group_gap_s: float = 3.0
    # Hysteresis: a segment must contain >=1 frame above the acceptance threshold and
    # may extend through neighbouring frames scoring >= threshold - extend_margin.
    extend_margin: float = 0.0
    segment_pad_s: float = 0.5
    max_results: int = 50


@dataclass
class Settings:
    data_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("VV_DATA_DIR", REPO_ROOT / "data")).resolve()
    )
    model_key: str = os.environ.get("VV_MODEL", "siglip2-base-p16-224")
    device: str = os.environ.get("VV_DEVICE", "auto")
    batch_size: int = int(os.environ.get("VV_BATCH", "32"))
    # On-device preprocessing (see benchmarks B06): "gpu" or "native".
    preprocess: str = os.environ.get("VV_PREPROCESS", "gpu")
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "vision_vault.sqlite3"

    @property
    def chroma_path(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def thumbs_path(self) -> Path:
        return self.data_dir / "thumbs"

    @property
    def uploads_path(self) -> Path:
        return self.data_dir / "uploads"

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.chroma_path, self.thumbs_path, self.uploads_path):
            p.mkdir(parents=True, exist_ok=True)
