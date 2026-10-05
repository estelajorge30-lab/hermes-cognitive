"""Embeddings guardados y búsqueda vectorial (F1.9, F1.10).

Se embeben threads, episodios e items (no cada turno). Cada vector guarda el modelo que lo
generó, así un cambio de modelo convive con los vectores viejos hasta re-embeber.

La búsqueda es fuerza bruta normalizada con numpy, cacheada en memoria por base y modelo. Sirve
holgado para decenas de miles de vectores; cuando la historia crezca más, este módulo es el que
cambia (sqlite-vec o un índice ANN), no la lógica de recuperación.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from array import array
from typing import Optional

from . import embeddings
from .storage.db import utc_now

try:
    import numpy as np
except ImportError:  # pragma: no cover - sin numpy, búsqueda lenta pero correcta
    np = None

BATCH = 32
TEXT_SQL = {
    "thread": "SELECT title || '. ' || COALESCE(summary, '') FROM threads WHERE thread_id = ?",
    "episode": "SELECT title || '. ' || COALESCE(summary, '') FROM episodes WHERE episode_id = ?",
    "item": "SELECT COALESCE(subject || ': ', '') || content FROM memory_items WHERE item_id = ?",
}


def _text(conn: sqlite3.Connection, owner_type: str, owner_id: str) -> Optional[str]:
    sql = TEXT_SQL.get(owner_type)
    row = conn.execute(sql, (owner_id,)).fetchone() if sql else None
    return row[0] if row and row[0] else None


def _pack(vector: list) -> bytes:
    if np is not None:
        v = np.asarray(vector, dtype=np.float32)
        n = float(np.linalg.norm(v)) or 1.0
        return (v / n).tobytes()
    norm = sum(x * x for x in vector) ** 0.5 or 1.0
    return array("f", (x / norm for x in vector)).tobytes()


def embed_owners(conn: sqlite3.Connection, owners: list, hermes_home: Optional[str] = None) -> int:
    """Calcula y guarda embeddings que falten o cuyo texto cambió. Devuelve cuántos escribió.

    Con embeddings desactivados no hay nada que hacer (``hermes cog process --embed-all`` los
    completa cuando se activen)."""
    config = embeddings.load_config(hermes_home)
    if config["embedding_backend"] != "ollama":
        return 0
    model = config["embedding_model"]
    pending = []
    for owner_type, owner_id in dict.fromkeys(tuple(o) for o in owners):
        text = _text(conn, owner_type, owner_id)
        if not text:
            continue
        sha = hashlib.sha256(text.encode()).hexdigest()
        row = conn.execute("SELECT text_sha FROM embeddings WHERE owner_type = ? AND owner_id = ? AND model = ?",
                           (owner_type, owner_id, model)).fetchone()
        if row is None or row["text_sha"] != sha:
            pending.append((owner_type, owner_id, text, sha))
    written = 0
    for start in range(0, len(pending), BATCH):
        chunk = pending[start:start + BATCH]
        result = embeddings.embed([c[2] for c in chunk], hermes_home)
        now = utc_now()
        for (owner_type, owner_id, _, sha), vector in zip(chunk, result["vectors"]):
            conn.execute(
                "INSERT INTO embeddings (owner_type, owner_id, model, dim, vector, text_sha, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(owner_type, owner_id, model) DO UPDATE SET "
                "dim = excluded.dim, vector = excluded.vector, text_sha = excluded.text_sha, created_at = excluded.created_at",
                (owner_type, owner_id, result["model"], len(vector), _pack(vector), sha, now),
            )
            written += 1
    return written


def embed_query(text: str, hermes_home: Optional[str] = None, timeout: float = 4.0) -> Optional[bytes]:
    try:
        result = embeddings.embed([text], hermes_home, timeout=timeout)
    except Exception:
        return None
    return _pack(result["vectors"][0]) if result.get("vectors") else None


class _Index:
    def __init__(self) -> None:
        self.signature = None
        self.keys: list = []
        self.matrix = None


_cache: dict = {}
_cache_lock = threading.Lock()


def _load(conn: sqlite3.Connection, db_key: str, model: str) -> _Index:
    sig = tuple(conn.execute("SELECT COUNT(*), MAX(created_at) FROM embeddings WHERE model = ?", (model,)).fetchone())
    with _cache_lock:
        index = _cache.setdefault((db_key, model), _Index())
        if index.signature == sig:
            return index
        rows = conn.execute("SELECT owner_type, owner_id, vector FROM embeddings WHERE model = ?", (model,)).fetchall()
        index.keys = [(r["owner_type"], r["owner_id"]) for r in rows]
        if np is not None and rows:
            index.matrix = np.vstack([np.frombuffer(r["vector"], dtype=np.float32) for r in rows])
        else:
            index.matrix = [array("f", r["vector"]) for r in rows]
        index.signature = sig
        return index


def search(conn: sqlite3.Connection, db_key: str, query_vector: bytes, *, model: str, k: int = 50,
           owner_types: tuple = ()) -> list[tuple]:
    """[(owner_type, owner_id, coseno)] ordenado de mayor a menor."""
    index = _load(conn, db_key, model)
    if not index.keys:
        return []
    if np is not None:
        q = np.frombuffer(query_vector, dtype=np.float32)
        if index.matrix.shape[1] != q.shape[0]:
            return []
        scores = index.matrix @ q
        order = np.argsort(-scores)
        ranked = ((index.keys[i], float(scores[i])) for i in order)
    else:
        q = array("f", query_vector)
        scored = [(key, sum(a * b for a, b in zip(vec, q))) for key, vec in zip(index.keys, index.matrix)]
        ranked = iter(sorted(scored, key=lambda kv: -kv[1]))
    out = []
    for (owner_type, owner_id), score in ranked:
        if owner_types and owner_type not in owner_types:
            continue
        out.append((owner_type, owner_id, score))
        if len(out) >= k:
            break
    return out
