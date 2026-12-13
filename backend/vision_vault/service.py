"""Application service: library management, a bounded indexing worker and search.

Used by the FastAPI app and the CLI. A single worker thread processes indexing jobs
sequentially (bounded GPU/RAM use); search runs concurrently and shares the loaded
model through the runtime's inference lock.
"""

from __future__ import annotations

import logging
import os
import queue
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from PIL import Image

from .config import ALLOWED_VIDEO_EXTENSIONS, SamplingConfig, Settings
from .indexing.pipeline import IndexingCancelled, index_video
from .models.registry import MODEL_SPECS, ModelRuntime, get_spec
from .retrieval.search import SearchRequest, SearchResponse, search
from .storage.db import MetaDB
from .storage.vectors import VectorStore
from .video.decode import VideoDecodeError, file_fingerprint, probe

log = logging.getLogger(__name__)


class ServiceError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def safe_display_name(name: str) -> str:
    base = Path(name.replace("\\", "/")).name
    stem, ext = os.path.splitext(base)
    stem = re.sub(r"[^\w\s.-]", "", stem, flags=re.UNICODE).strip()[:120] or "video"
    return f"{stem}{ext.lower()}"


class VaultService:
    def __init__(self, settings: Settings | None = None, runtime: ModelRuntime | None = None,
                 start_worker: bool = True):
        self.settings = settings or Settings()
        self.settings.ensure_dirs()
        self.db = MetaDB(self.settings.db_path)
        self.store = VectorStore(self.settings.chroma_path)
        self.runtime = runtime or ModelRuntime(self.settings.device, self.settings.preprocess)
        self._queue: queue.Queue[str] = queue.Queue()
        self._enqueue_lock = threading.Lock()
        self._cancel: dict[str, threading.Event] = {}
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self.started_at = time.time()
        for job in self.db.recover_interrupted():
            self._queue.put(job["id"])
        if start_worker:
            self.start_worker()

    # ---- lifecycle ----------------------------------------------------------
    def start_worker(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._run_worker, name="vv-indexer", daemon=True)
        self._worker.start()

    def shutdown(self, timeout: float = 5.0) -> None:
        self._stop.set()
        for ev in self._cancel.values():
            ev.set()
        self._queue.put("__stop__")
        if self._worker:
            self._worker.join(timeout)
        self.db.close()

    def wait_idle(self, timeout: float = 600) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.1)
        return False

    # ---- library ------------------------------------------------------------
    def register_file(self, src: Path, display_name: str, *, move: bool, source: str) -> tuple[dict, bool]:
        """Validate and register a video. Returns (video, created). Content-identical
        files map to the same video_id regardless of filename."""
        ext = Path(display_name).suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            raise ServiceError(f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}")
        try:
            info = probe(src)
        except VideoDecodeError as exc:
            raise ServiceError(f"Invalid video: {exc}", 422) from exc
        sha = file_fingerprint(src)
        existing = self.db.get_video_by_sha(sha)
        if existing:
            if move:
                Path(src).unlink(missing_ok=True)
            return existing, False
        vid = "vid_" + sha[:16]
        dest_dir = self.settings.uploads_path / vid
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"source{ext}"
        if move:
            shutil.move(str(src), dest)
        else:
            shutil.copy2(src, dest)
        video = self.db.add_video(
            id=vid, sha256=sha, filename=safe_display_name(display_name), stored_path=str(dest),
            source=source, size_bytes=dest.stat().st_size, duration_s=info.duration_s, fps=info.fps,
            width=info.width, height=info.height, codec=info.codec, is_vfr=int(bool(info.is_vfr)),
            status="registered",
        )
        return video, True

    def list_videos(self, model_key: str | None = None) -> list[dict]:
        mk = model_key or self.settings.model_key
        out = []
        for v in self.db.list_videos():
            out.append(self._decorate(v, mk))
        return out

    def get_video(self, video_id: str, model_key: str | None = None) -> dict:
        v = self.db.get_video(video_id)
        if not v:
            raise ServiceError("Video not found.", 404)
        d = self._decorate(v, model_key or self.settings.model_key)
        d["generations"] = self.db.generations_for_video(video_id)
        return d

    def _decorate(self, v: dict, model_key: str) -> dict:
        d = {k: val for k, val in v.items() if k != "stored_path"}  # never expose server paths
        gen = self.db.active_generation(v["id"], model_key)
        d["index"] = None if not gen else {
            "generation_id": gen["id"], "model_key": gen["model_key"], "n_vectors": gen["n_vectors"],
            "n_decoded": gen["n_decoded"], "sampling": gen["sampling"], "timings": gen["timings"],
            "finished_at": gen["finished_at"],
        }
        d["searchable"] = gen is not None
        d["job"] = self.db.open_job_for_video(v["id"])
        d["last_job"] = self.db.latest_job_for_video(v["id"])
        return d

    def video_path(self, video_id: str) -> Path:
        v = self.db.get_video(video_id)
        if not v:
            raise ServiceError("Video not found.", 404)
        p = Path(v["stored_path"]).resolve()
        if not p.is_file():
            raise ServiceError("Video file is missing on disk.", 410)
        return p

    def delete_video(self, video_id: str) -> None:
        v = self.db.get_video(video_id)
        if not v:
            raise ServiceError("Video not found.", 404)
        job = self.db.open_job_for_video(video_id)
        if job:
            ev = self._cancel.get(job["id"])
            if ev:
                ev.set()
            self.db.update_job(job["id"], status="cancelled", finished_at=time.time(), message="Video deleted")
            deadline = time.time() + 30
            while job["id"] in self._cancel and time.time() < deadline:
                time.sleep(0.05)
        for g in self.db.generations_for_video(video_id):
            try:
                self.store.delete_generation(g["model_key"], g["id"])
            except Exception:
                log.exception("vector cleanup failed for %s", g["id"])
        self.db.delete_video(video_id)
        shutil.rmtree(self.settings.thumbs_path / video_id, ignore_errors=True)
        # Only files the app itself stored under uploads/<video_id> are removed.
        upload_dir = (self.settings.uploads_path / video_id).resolve()
        if upload_dir.parent == self.settings.uploads_path.resolve():
            shutil.rmtree(upload_dir, ignore_errors=True)

    # ---- jobs ---------------------------------------------------------------
    def enqueue_index(self, video_id: str, model_key: str | None = None,
                      sampling: SamplingConfig | None = None) -> dict:
        mk = model_key or self.settings.model_key
        get_spec(mk)
        effective = (sampling or self.settings.sampling).as_dict()
        with self._enqueue_lock:
            if not self.db.get_video(video_id):
                raise ServiceError("Video not found.", 404)
            open_job = self.db.open_job_for_video(video_id)
            if open_job:
                if open_job["model_key"] != mk or (open_job["sampling"] or self.settings.sampling.as_dict()) != effective:
                    raise ServiceError("This video already has an indexing job with different settings.", 409)
                return open_job
            job = self.db.new_job(video_id, mk, sampling=effective)
            self._queue.put(job["id"])
            return job

    def _run_worker(self) -> None:
        while not self._stop.is_set():
            jid = self._queue.get()
            try:
                if jid == "__stop__":
                    return
                self._process(jid)
            except Exception:
                log.exception("worker error on %s", jid)
            finally:
                self._queue.task_done()

    def _process(self, jid: str) -> None:
        job = self.db.get_job(jid)
        if not job or job["status"] != "queued":
            return
        video = self.db.get_video(job["video_id"])
        if not video:
            self.db.update_job(jid, status="failed", message="Video no longer exists", finished_at=time.time())
            return
        cancel = threading.Event()
        self._cancel[jid] = cancel
        self.db.update_job(jid, status="running", started_at=time.time(), stage="loading model", progress=0.0)
        self.db.set_video_status(video["id"], "indexing")
        last = [0.0]

        def progress(p: float, stage: str) -> None:
            now = time.time()
            if now - last[0] > 0.25 or p >= 1.0:
                last[0] = now
                self.db.update_job(jid, progress=round(p, 4), stage=stage)

        try:
            encoder = self.runtime.get(job["model_key"])
            sampling = SamplingConfig(**job["sampling"]) if job["sampling"] else self.settings.sampling
            model_info = encoder.describe()
            identity = ("family", "checkpoint", "revision", "pretrained", "dim", "preprocess", "normalization", "metric")
            for gen in self.db.active_generations(job["model_key"]):
                indexed = gen["model_info"] or {}
                if any(k in indexed and indexed[k] != model_info.get(k) for k in identity):
                    raise ServiceError("The active library uses a different embedding configuration. Use its original model and preprocessing settings or a separate data directory.")
            res = index_video(
                video=video, encoder=encoder, store=self.store, db=self.db,
                thumbs_root=self.settings.thumbs_path, sampling=sampling,
                batch_size=self.settings.batch_size, infer_lock=self.runtime.infer_lock,
                progress=progress, cancel=cancel, publish=False,
            )
            self.db.publish_generation(res.generation_id, job_id=jid)
        except IndexingCancelled:
            self.db.update_job(jid, status="cancelled", finished_at=time.time(), message="Cancelled")
            self._restore_status(video["id"])
        except Exception as exc:
            log.exception("indexing failed for %s", video["id"])
            self.db.update_job(jid, status="failed", finished_at=time.time(), message=str(exc)[:500])
            if self.db.get_video(video["id"]):
                has_active = any(g["status"] == "active" for g in self.db.generations_for_video(video["id"]))
                self.db.set_video_status(video["id"], "ready" if has_active else "failed",
                                         None if has_active else str(exc)[:500])
        finally:
            self._cancel.pop(jid, None)

    def _restore_status(self, video_id: str) -> None:
        if self.db.get_video(video_id):
            has_active = any(g["status"] == "active" for g in self.db.generations_for_video(video_id))
            self.db.set_video_status(video_id, "ready" if has_active else "registered")

    # ---- search -------------------------------------------------------------
    def search(self, req: SearchRequest) -> SearchResponse:
        get_spec(req.model_key)
        encoder = self.runtime.get(req.model_key)
        res = search(req, encoder=encoder, store=self.store, db=self.db, cfg=self.settings.retrieval,
                     default_threshold={m: MODEL_SPECS[req.model_key].threshold_for(m) for m in ("text", "image")},
                     extend_margin=MODEL_SPECS[req.model_key].extend_margin,
                     infer_lock=self.runtime.infer_lock)
        self.db.log_search(res.mode, req.text if req.text else "[image]", req.model_key,
                           len(res.segments), res.latency_ms)
        return res

    def load_query_image(self, data: bytes) -> Image.Image:
        import io

        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except Exception as exc:
            raise ServiceError("Could not decode the reference image.", 422) from exc
        if img.width < 16 or img.height < 16:
            raise ServiceError("Reference image is too small.", 422)
        return img.convert("RGB")

    @staticmethod
    def new_temp_name() -> str:
        return uuid.uuid4().hex
