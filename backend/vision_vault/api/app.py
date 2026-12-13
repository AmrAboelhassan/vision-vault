"""FastAPI application. Loopback-only by default (see scripts/start.ps1)."""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import tempfile
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .. import __version__
from ..config import MAX_QUERY_IMAGE_BYTES, MAX_UPLOAD_BYTES, REPO_ROOT, SamplingConfig, Settings
from ..models.registry import MODEL_SPECS, get_spec
from ..retrieval.search import SearchPolicy, SearchRequest
from ..service import ServiceError, VaultService

log = logging.getLogger("vision_vault.api")

BROWSER_PLAYABLE = {"h264", "vp8", "vp9", "av1", "hevc"}
ID_RE = re.compile(r"^(vid|gen|job)_[0-9a-f]{16}$")
THUMB_RE = re.compile(r"^\d{6}\.jpg$")
REPORTS_DIR = REPO_ROOT / "benchmarks" / "reports"


class TextSearchBody(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    model_key: Optional[str] = None
    video_ids: Optional[list[str]] = None
    t_min: Optional[float] = Field(default=None, ge=0)
    t_max: Optional[float] = Field(default=None, ge=0)
    threshold: Optional[float] = Field(default=None, ge=-1, le=1)
    max_results: int = Field(default=20, ge=1, le=50)
    policy: SearchPolicy = "strict"


class IndexSampling(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    strategy: Literal["fixed", "hybrid"]
    interval_s: float = Field(ge=0.5, le=10)
    dedup: bool

    def effective(self, base: SamplingConfig) -> SamplingConfig:
        if self.strategy == "hybrid" and self.interval_s < base.min_gap_s:
            raise ServiceError("Adaptive interval must be at least the minimum sample gap.", 422)
        return replace(base, **self.model_dump())


class IndexBody(BaseModel):
    model_key: Optional[str] = None
    sampling: IndexSampling | None = None


def _check_id(value: str, prefix: str) -> str:
    if not ID_RE.match(value) or not value.startswith(prefix + "_"):
        raise HTTPException(404, "Not found")
    return value


def create_app(service: VaultService | None = None, settings: Settings | None = None) -> FastAPI:
    holder: dict[str, VaultService] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        holder["svc"] = service or VaultService(settings)
        if os.environ.get("VV_PRELOAD", "1") == "1" and service is None:
            try:
                holder["svc"].runtime.get(holder["svc"].settings.model_key)
            except Exception:  # surfaced through /api/ready
                log.exception("model preload failed")
        yield
        if service is None:
            holder["svc"].shutdown()

    app = FastAPI(title="Vision Vault", version=__version__, lifespan=lifespan)

    def svc() -> VaultService:
        return holder["svc"]

    @app.exception_handler(ServiceError)
    async def _service_error(_: Request, exc: ServiceError):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    @app.exception_handler(ValueError)
    async def _value_error(_: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    # ---- health -------------------------------------------------------------
    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__}

    @app.get("/api/ready")
    def ready():
        s = svc()
        loaded = s.runtime.loaded()
        ok = s.settings.model_key in loaded
        body = {"ready": ok, "default_model": s.settings.model_key, "loaded_models": loaded}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/api/models")
    def models():
        s = svc()
        out = []
        for k, spec in MODEL_SPECS.items():
            out.append({
                "key": k, "checkpoint": spec.checkpoint, "pretrained": spec.pretrained, "license": spec.license,
                "default_threshold": spec.default_threshold,
                "image_threshold": spec.threshold_for("image"), "extend_margin": spec.extend_margin, "loaded": k in s.runtime.loaded(),
                "is_default": k == s.settings.model_key, "notes": spec.notes,
            })
        return {"models": out, "default": s.settings.model_key, "score": "cosine similarity (not a probability)"}

    # ---- library ------------------------------------------------------------
    @app.get("/api/videos")
    def list_videos(model_key: Optional[str] = None):
        vids = svc().list_videos(model_key)
        for v in vids:
            v["browser_playable"] = (v.get("codec") or "").lower() in BROWSER_PLAYABLE
        return {"videos": vids}

    @app.post("/api/videos", status_code=201)
    async def upload_video(file: UploadFile = File(...), auto_index: bool = Form(True),
                           model_key: Optional[str] = Form(None), sampling: Optional[str] = Form(None)):
        s = svc()
        if model_key is not None:
            get_spec(model_key)
        try:
            config = IndexSampling.model_validate_json(sampling).effective(s.settings.sampling) if sampling is not None else None
        except ValidationError as exc:
            errors = "; ".join(f"{'.'.join(map(str, row['loc'])) or 'sampling'}: {row['msg']}" for row in exc.errors())
            raise ServiceError(f"Invalid indexing settings. {errors}", 422) from exc
        name = file.filename or "video"
        tmp_dir = s.settings.uploads_path / "_incoming"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = tmp_dir / s.new_temp_name()
        size = 0
        try:
            with open(tmp, "wb") as fh:
                while chunk := await file.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise ServiceError("File exceeds the maximum upload size.", 413)
                    fh.write(chunk)
            if size == 0:
                raise ServiceError("Uploaded file is empty.", 422)
            video, created = s.register_file(tmp, name, move=True, source="upload")
        finally:
            tmp.unlink(missing_ok=True)
        job = None
        if auto_index and (created or not s.db.active_generation(video["id"], model_key or s.settings.model_key)):
            job = s.enqueue_index(video["id"], model_key, config)
        return {"video": s.get_video(video["id"]), "created": created, "job": job}

    @app.get("/api/videos/{video_id}")
    def get_video(video_id: str, model_key: Optional[str] = None):
        v = svc().get_video(_check_id(video_id, "vid"), model_key)
        v["browser_playable"] = (v.get("codec") or "").lower() in BROWSER_PLAYABLE
        return v

    @app.delete("/api/videos/{video_id}")
    def delete_video(video_id: str):
        svc().delete_video(_check_id(video_id, "vid"))
        return {"deleted": video_id}

    @app.post("/api/videos/{video_id}/index", status_code=202)
    def reindex(video_id: str, body: IndexBody | None = None):
        s = svc()
        config = body.sampling.effective(s.settings.sampling) if body and body.sampling else None
        return s.enqueue_index(_check_id(video_id, "vid"), body.model_key if body else None, config)

    @app.get("/api/videos/{video_id}/stream")
    def stream(video_id: str):
        path = svc().video_path(_check_id(video_id, "vid"))
        media = {".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime",
                 ".mkv": "video/x-matroska", ".avi": "video/x-msvideo"}.get(path.suffix.lower(), "application/octet-stream")
        return FileResponse(path, media_type=media, headers={"Accept-Ranges": "bytes", "Cache-Control": "no-store"})

    @app.get("/api/videos/{video_id}/poster")
    def poster(video_id: str):
        s = svc()
        vid = _check_id(video_id, "vid")
        gen = s.db.active_generation(vid, s.settings.model_key)
        if gen is None:
            gens = [g for g in s.db.generations_for_video(vid) if g["status"] == "active"]
            gen = gens[0] if gens else None
        if gen is None:
            raise HTTPException(404, "No thumbnail yet")
        return _thumb_response(s, vid, gen["id"], "000000.jpg")

    @app.get("/api/thumbs/{video_id}/{gen_id}/{name}")
    def thumb(video_id: str, gen_id: str, name: str):
        return _thumb_response(svc(), _check_id(video_id, "vid"), _check_id(gen_id, "gen"), name)

    def _thumb_response(s: VaultService, vid: str, gid: str, name: str):
        if not THUMB_RE.match(name):
            raise HTTPException(404, "Not found")
        root = s.settings.thumbs_path.resolve()
        p = (root / vid / gid / name).resolve()
        if root not in p.parents or not p.is_file():
            raise HTTPException(404, "Not found")
        return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})

    # ---- jobs ---------------------------------------------------------------
    @app.get("/api/jobs")
    def jobs(limit: int = 50):
        return {"jobs": svc().db.list_jobs(min(max(limit, 1), 200))}

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        j = svc().db.get_job(_check_id(job_id, "job"))
        if not j:
            raise HTTPException(404, "Job not found")
        return j

    # ---- search -------------------------------------------------------------
    def _validate_videos(s: VaultService, ids: Optional[list[str]]) -> Optional[list[str]]:
        if not ids:
            return None
        for i in ids:
            _check_id(i, "vid")
        return ids

    def _response(res, s: VaultService):
        names = {v["id"]: v for v in s.db.list_videos()}
        segs = []
        for seg in res.segments:
            v = names.get(seg["video_id"], {})
            seg["filename"] = v.get("filename")
            seg["duration_s"] = v.get("duration_s")
            segs.append(seg)
        d = res.__dict__.copy()
        d["segments"] = segs
        d["score_semantics"] = "cosine similarity between query and frame embeddings; not a probability"
        return d

    @app.post("/api/search/text")
    def search_text(body: TextSearchBody):
        s = svc()
        req = SearchRequest(text=body.query, model_key=body.model_key or s.settings.model_key,
                            video_ids=_validate_videos(s, body.video_ids), t_min=body.t_min, t_max=body.t_max,
                            threshold=body.threshold, max_results=body.max_results, policy=body.policy)
        return _response(s.search(req), s)

    @app.post("/api/search/image")
    async def search_image(file: UploadFile = File(...), model_key: Optional[str] = Form(None),
                           video_ids: Optional[str] = Form(None), t_min: Optional[float] = Form(None),
                           t_max: Optional[float] = Form(None), threshold: Optional[float] = Form(None),
                           max_results: int = Form(20), policy: SearchPolicy = Form("strict")):
        s = svc()
        ext = Path(file.filename or "").suffix.lower()
        from ..config import ALLOWED_IMAGE_EXTENSIONS

        if ext and ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise ServiceError(f"Unsupported image type '{ext}'.", 415)
        data = await file.read(MAX_QUERY_IMAGE_BYTES + 1)
        if len(data) > MAX_QUERY_IMAGE_BYTES:
            raise ServiceError("Reference image is too large.", 413)
        img = s.load_query_image(data)
        vids = [v for v in (video_ids or "").split(",") if v.strip()] or None
        if threshold is not None and not -1 <= threshold <= 1:
            raise ServiceError("threshold must be in [-1, 1].")
        req = SearchRequest(image=img, model_key=model_key or s.settings.model_key,
                            video_ids=_validate_videos(s, vids), t_min=t_min, t_max=t_max, threshold=threshold,
                            max_results=max(1, min(max_results, 50)), policy=policy)
        return _response(s.search(req), s)

    # ---- analytics ----------------------------------------------------------
    @app.get("/api/analytics")
    def analytics():
        s = svc()
        gens = s.db.q("SELECT g.*, v.duration_s, v.filename FROM generations g JOIN videos v ON v.id=g.video_id"
                      " WHERE g.status='active'")
        searches = s.db.q("SELECT mode, latency_ms, n_results, ts FROM search_log ORDER BY ts DESC LIMIT 500")
        lat = sorted(r["latency_ms"] for r in searches)

        def pct(p):
            return None if not lat else round(lat[min(len(lat) - 1, int(p * (len(lat) - 1) + 0.5))], 2)

        idx = []
        for g in gens:
            t = (g.get("timings") or {}).get("total_s")
            idx.append({
                "video_id": g["video_id"], "filename": g["filename"], "model_key": g["model_key"],
                "duration_s": g["duration_s"], "n_decoded": g["n_decoded"], "n_vectors": g["n_vectors"],
                "timings": g["timings"], "realtime_factor": round(g["duration_s"] / t, 2) if t else None,
            })
        jobs = s.db.q("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")
        sysinfo = _system_info(s)
        return {
            "library": {"videos": len(s.db.list_videos()), "indexed": len({g['video_id'] for g in gens}),
                        "vectors": sum(g["n_vectors"] for g in gens),
                        "hours": round(sum((g["duration_s"] or 0) for g in gens) / 3600, 4)},
            "indexing": idx,
            "jobs": {r["status"]: r["n"] for r in jobs},
            "search": {"count": len(searches), "p50_ms": pct(0.5), "p95_ms": pct(0.95),
                       "recent": searches[:50]},
            "system": sysinfo,
            "config": {"sampling": s.settings.sampling.as_dict(), "retrieval": s.settings.retrieval.__dict__,
                       "batch_size": s.settings.batch_size, "default_model": s.settings.model_key},
        }

    @app.get("/api/benchmarks")
    def benchmarks():
        out = {}
        if REPORTS_DIR.is_dir():
            for p in sorted(REPORTS_DIR.glob("*.json")):
                try:
                    out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    out[p.stem] = {"error": "unreadable"}
        return {"reports": out}

    # ---- frontend -----------------------------------------------------------
    dist = REPO_ROOT / "frontend" / "dist"
    if dist.is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404, "Not found")
            f = (dist / path).resolve()
            if path and dist.resolve() in f.parents and f.is_file():
                return FileResponse(f)
            return FileResponse(dist / "index.html")

    return app


def _system_info(s: VaultService) -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform(), "device_setting": s.settings.device,
            "uptime_s": round(time.time() - s.started_at, 1)}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            info["gpu"] = torch.cuda.get_device_name(0)
            info["vram_total_mb"] = round(total / 2**20)
            info["vram_used_mb"] = round((total - free) / 2**20)
            info["vram_peak_alloc_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    except Exception:
        pass
    try:
        info["data_disk_mb"] = round(sum(f.stat().st_size for f in s.settings.data_dir.rglob("*") if f.is_file()) / 2**20, 1)
    except Exception:
        pass
    return info
