"""Vector store wrapper around ChromaDB.

* One collection per (model_key, index schema version). Different embedding
  spaces are never mixed.
* The distance metric is explicit: cosine (`hnsw:space=cosine`). Similarity is
  reported as 1 - cosine_distance.
* Every record carries its generation_id. Search restricts to the active
  generation ids recorded in SQLite, so stale or partially written records can
  never be returned, even if a cleanup step failed.
"""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

from ..config import INDEX_SCHEMA_VERSION

log = logging.getLogger(__name__)

ADD_CHUNK = 2000


def collection_name(model_key: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]", "-", model_key)
    return f"vv{INDEX_SCHEMA_VERSION}_{slug}"[:63]


class VectorStore:
    def __init__(self, path: Path):
        import chromadb
        import logging

        from chromadb.config import Settings as ChromaSettings

        # telemetry is disabled below; chromadb 0.6.3 + posthog>=6 still logs a harmless capture() error
        logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(self.path), settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False)
        )
        self._lock = threading.RLock()
        self._cols: dict[str, Any] = {}

    def collection(self, model_key: str, dim: int | None = None):
        with self._lock:
            name = collection_name(model_key)
            if name not in self._cols:
                col = self.client.get_or_create_collection(
                    name=name,
                    metadata={"hnsw:space": "cosine", "hnsw:search_ef": 200, "hnsw:construction_ef": 200,
                              "model_key": model_key, "schema_version": INDEX_SCHEMA_VERSION},
                )
                space = (col.metadata or {}).get("hnsw:space")
                if space != "cosine":
                    raise RuntimeError(f"Collection {name} uses metric {space!r}, expected cosine")
                self._cols[name] = col
            return self._cols[name]

    def add(self, model_key: str, ids: list[str], embeddings: np.ndarray, metadatas: list[dict]) -> None:
        col = self.collection(model_key)
        emb = np.asarray(embeddings, dtype=np.float32)
        for i in range(0, len(ids), ADD_CHUNK):
            col.add(
                ids=ids[i : i + ADD_CHUNK],
                embeddings=emb[i : i + ADD_CHUNK].tolist(),
                metadatas=metadatas[i : i + ADD_CHUNK],
            )

    def delete_generation(self, model_key: str, generation_id: str) -> None:
        col = self.collection(model_key)
        col.delete(where={"generation_id": generation_id})

    def count_generation(self, model_key: str, generation_id: str) -> int:
        col = self.collection(model_key)
        return len(col.get(where={"generation_id": generation_id}, include=[])["ids"])

    def query(self, model_key: str, query: np.ndarray, *, generation_ids: list[str], n: int,
              t_min: float | None = None, t_max: float | None = None) -> list[dict]:
        """Return up to n nearest records as dicts with 'score' = cosine similarity."""
        if not generation_ids:
            return []
        col = self.collection(model_key)
        conds: list[dict] = [
            {"generation_id": {"$in": generation_ids}} if len(generation_ids) > 1
            else {"generation_id": generation_ids[0]}
        ]
        if t_min is not None:
            conds.append({"t_end": {"$gte": float(t_min)}})
        if t_max is not None:
            conds.append({"t_start": {"$lte": float(t_max)}})
        where = conds[0] if len(conds) == 1 else {"$and": conds}
        total = col.count()
        if total == 0:
            return []
        res = col.query(
            query_embeddings=[np.asarray(query, dtype=np.float32).reshape(-1).tolist()],
            n_results=max(1, min(n, total)),
            where=where,
            include=["metadatas", "distances"],
        )
        out = []
        for rid, md, dist in zip(res["ids"][0], res["metadatas"][0], res["distances"][0]):
            out.append({"id": rid, **md, "score": float(1.0 - dist)})
        return out

    def exact_query(self, model_key: str, query: np.ndarray, *, generation_ids: list[str], n: int) -> list[dict]:
        """Brute-force NumPy reference search (used to validate ANN results)."""
        col = self.collection(model_key)
        got = col.get(where={"generation_id": {"$in": generation_ids}} if len(generation_ids) > 1
                      else {"generation_id": generation_ids[0]}, include=["embeddings", "metadatas"])
        if not got["ids"]:
            return []
        E = np.asarray(got["embeddings"], dtype=np.float32)
        s = E @ np.asarray(query, dtype=np.float32).reshape(-1)
        order = np.lexsort((np.array(got["ids"]), -s))[:n]
        return [{"id": got["ids"][i], **got["metadatas"][i], "score": float(s[i])} for i in order]
