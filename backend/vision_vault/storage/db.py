"""SQLite metadata store: videos, index generations, jobs and a search log."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL UNIQUE,
    filename TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    source TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    duration_s REAL,
    fps REAL,
    width INTEGER,
    height INTEGER,
    codec TEXT,
    is_vfr INTEGER,
    status TEXT NOT NULL DEFAULT 'registered',
    error TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS generations (
    id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    model_key TEXT NOT NULL,
    model_info TEXT NOT NULL,
    sampling TEXT NOT NULL,
    schema_version INTEGER NOT NULL,
    status TEXT NOT NULL,
    n_decoded INTEGER DEFAULT 0,
    n_sampled INTEGER DEFAULT 0,
    n_vectors INTEGER DEFAULT 0,
    timings TEXT,
    error TEXT,
    started_at REAL NOT NULL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS ix_gen_video ON generations(video_id, model_key, status);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    model_key TEXT NOT NULL,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0,
    stage TEXT,
    message TEXT,
    sampling TEXT,
    generation_id TEXT,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS ix_jobs_video ON jobs(video_id, created_at);
CREATE TABLE IF NOT EXISTS search_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    mode TEXT NOT NULL,
    query TEXT,
    model_key TEXT NOT NULL,
    n_results INTEGER NOT NULL,
    latency_ms REAL NOT NULL
);
"""

JSON_COLS = {"model_info", "sampling", "timings"}


def _row(r: sqlite3.Row | None) -> dict[str, Any] | None:
    if r is None:
        return None
    d = dict(r)
    for k in JSON_COLS & d.keys():
        if d[k]:
            d[k] = json.loads(d[k])
    if "is_vfr" in d and d["is_vfr"] is not None:
        d["is_vfr"] = bool(d["is_vfr"])
    return d


class MetaDB:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)
        with self.tx() as c:
            if "sampling" not in {row[1] for row in c.execute("PRAGMA table_info(jobs)")}:
                c.execute("ALTER TABLE jobs ADD COLUMN sampling TEXT")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def q(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [_row(r) for r in self._conn.execute(sql, args).fetchall()]  # type: ignore[misc]

    def q1(self, sql: str, args: tuple = ()) -> dict[str, Any] | None:
        with self._lock:
            return _row(self._conn.execute(sql, args).fetchone())

    def x(self, sql: str, args: tuple = ()) -> None:
        with self._lock:
            self._conn.execute(sql, args)

    # ---- videos -------------------------------------------------------------
    def add_video(self, **v: Any) -> dict:
        v.setdefault("created_at", time.time())
        cols = ",".join(v)
        qs = ",".join("?" for _ in v)
        self.x(f"INSERT INTO videos ({cols}) VALUES ({qs})", tuple(v.values()))
        return self.get_video(v["id"])  # type: ignore[return-value]

    def get_video(self, video_id: str) -> dict | None:
        return self.q1("SELECT * FROM videos WHERE id=?", (video_id,))

    def get_video_by_sha(self, sha: str) -> dict | None:
        return self.q1("SELECT * FROM videos WHERE sha256=?", (sha,))

    def list_videos(self) -> list[dict]:
        return self.q("SELECT * FROM videos ORDER BY created_at DESC, id")

    def set_video_status(self, video_id: str, status: str, error: str | None = None) -> None:
        self.x("UPDATE videos SET status=?, error=? WHERE id=?", (status, error, video_id))

    def delete_video(self, video_id: str) -> None:
        with self.tx() as c:
            c.execute("DELETE FROM generations WHERE video_id=?", (video_id,))
            c.execute("DELETE FROM jobs WHERE video_id=?", (video_id,))
            c.execute("DELETE FROM videos WHERE id=?", (video_id,))

    # ---- generations --------------------------------------------------------
    def new_generation(self, video_id: str, model_key: str, model_info: dict, sampling: dict,
                       schema_version: int) -> str:
        gid = "gen_" + uuid.uuid4().hex[:16]
        self.x(
            "INSERT INTO generations (id, video_id, model_key, model_info, sampling, schema_version,"
            " status, started_at) VALUES (?,?,?,?,?,?,?,?)",
            (gid, video_id, model_key, json.dumps(model_info), json.dumps(sampling), schema_version,
             "building", time.time()),
        )
        return gid

    def finish_generation(self, gid: str, *, status: str, n_decoded: int = 0, n_sampled: int = 0,
                          n_vectors: int = 0, timings: dict | None = None, error: str | None = None) -> None:
        self.x(
            "UPDATE generations SET status=?, n_decoded=?, n_sampled=?, n_vectors=?, timings=?, error=?,"
            " finished_at=? WHERE id=?",
            (status, n_decoded, n_sampled, n_vectors, json.dumps(timings or {}), error, time.time(), gid),
        )

    def publish_generation(self, gid: str, *, job_id: str | None = None) -> list[str]:
        """Atomically make `gid` the active generation; returns superseded generation ids."""
        with self.tx() as c:
            g = c.execute("SELECT * FROM generations WHERE id=?", (gid,)).fetchone()
            if g is None or g["status"] not in {"ready", "superseded"}:
                raise ValueError("Only a completed generation can become active.")
            if job_id is not None:
                updated = c.execute(
                    "UPDATE jobs SET status='done', progress=1, stage='done', generation_id=?, finished_at=?, message=?"
                    " WHERE id=? AND video_id=? AND model_key=? AND status='running'",
                    (gid, time.time(), f"{g['n_vectors']} vectors from {g['n_decoded']} decoded frames",
                     job_id, g['video_id'], g['model_key']),
                )
                if updated.rowcount != 1:
                    raise ValueError("The indexing job is no longer running.")
                c.execute("UPDATE videos SET status='ready', error=NULL WHERE id=?", (g['video_id'],))
            old = [r[0] for r in c.execute(
                "SELECT id FROM generations WHERE video_id=? AND model_key=? AND status='active'",
                (g["video_id"], g["model_key"]),
            ).fetchall()]
            if old:
                c.execute(
                    "UPDATE generations SET status='superseded' WHERE id IN (%s)" % ",".join("?" * len(old)), old
                )
            c.execute("UPDATE generations SET status='active' WHERE id=?", (gid,))
        return old

    def active_generation(self, video_id: str, model_key: str) -> dict | None:
        return self.q1(
            "SELECT * FROM generations WHERE video_id=? AND model_key=? AND status='active'",
            (video_id, model_key),
        )

    def active_generations(self, model_key: str, video_ids: list[str] | None = None) -> list[dict]:
        sql = ("SELECT g.*, v.filename, v.duration_s FROM generations g JOIN videos v ON v.id=g.video_id"
               " WHERE g.model_key=? AND g.status='active'")
        args: list[Any] = [model_key]
        if video_ids:
            sql += " AND g.video_id IN (%s)" % ",".join("?" * len(video_ids))
            args += video_ids
        return self.q(sql, tuple(args))

    def generations_for_video(self, video_id: str) -> list[dict]:
        return self.q("SELECT * FROM generations WHERE video_id=? ORDER BY started_at DESC", (video_id,))

    # ---- jobs ---------------------------------------------------------------
    def new_job(self, video_id: str, model_key: str, kind: str = "index", *, sampling: dict | None = None) -> dict:
        jid = "job_" + uuid.uuid4().hex[:16]
        with self.tx() as c:
            c.execute("INSERT INTO jobs (id, video_id, kind, model_key, status, progress, stage, created_at, sampling)"
                      " VALUES (?,?,?,?,?,?,?,?,?)", (jid, video_id, kind, model_key, "queued", 0.0, "queued",
                                                       time.time(), json.dumps(sampling) if sampling is not None else None))
            c.execute("UPDATE videos SET status='queued', error=NULL WHERE id=?", (video_id,))
        return self.get_job(jid)  # type: ignore[return-value]

    def get_job(self, jid: str) -> dict | None:
        return self.q1("SELECT * FROM jobs WHERE id=?", (jid,))

    def update_job(self, jid: str, **fields: Any) -> None:
        sets = ",".join(f"{k}=?" for k in fields)
        self.x(f"UPDATE jobs SET {sets} WHERE id=?", (*fields.values(), jid))

    def list_jobs(self, limit: int = 50) -> list[dict]:
        return self.q("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,))

    def open_job_for_video(self, video_id: str) -> dict | None:
        return self.q1(
            "SELECT * FROM jobs WHERE video_id=? AND status IN ('queued','running') ORDER BY created_at DESC",
            (video_id,),
        )

    def latest_job_for_video(self, video_id: str) -> dict | None:
        return self.q1("SELECT * FROM jobs WHERE video_id=? ORDER BY created_at DESC LIMIT 1", (video_id,))

    def recover_interrupted(self) -> list[dict]:
        """On startup: jobs left 'running' by a crash are marked failed; their building
        generations are marked failed (never published). Queued jobs are returned for requeue."""
        with self.tx() as c:
            c.execute(
                "UPDATE jobs SET status='failed', message='Interrupted by application restart', finished_at=?"
                " WHERE status='running'",
                (time.time(),),
            )
            c.execute("UPDATE generations SET status='failed', error='interrupted' WHERE status='building'")
            c.execute(
                "UPDATE videos SET status=CASE WHEN EXISTS (SELECT 1 FROM generations g WHERE g.video_id=videos.id"
                " AND g.status='active') THEN 'ready' ELSE 'failed' END, error=CASE WHEN EXISTS (SELECT 1 FROM"
                " generations g WHERE g.video_id=videos.id AND g.status='active') THEN NULL ELSE"
                " 'Indexing interrupted' END WHERE status='indexing'"
            )
        return self.q("SELECT * FROM jobs WHERE status='queued' ORDER BY created_at")

    # ---- search log ---------------------------------------------------------
    def log_search(self, mode: str, query: str | None, model_key: str, n_results: int, latency_ms: float) -> None:
        self.x(
            "INSERT INTO search_log (ts, mode, query, model_key, n_results, latency_ms) VALUES (?,?,?,?,?,?)",
            (time.time(), mode, query, model_key, n_results, latency_ms),
        )
