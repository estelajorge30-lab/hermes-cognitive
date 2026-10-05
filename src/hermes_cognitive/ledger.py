"""Immutable Experience Ledger (§19–§20): lo que realmente ocurrió.

Append-only (triggers en SQLite) y encadenado: cada evento guarda el hash del anterior, así
que cualquier modificación, borrado o reordenamiento se detecta con ``verify()``. El
contenido grande va a ``blobs`` direccionado por sha256 y el evento guarda la referencia
``{"$blob": sha}``, que también queda cubierta por la cadena.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import zlib
from dataclasses import dataclass
from typing import Any, Iterator, Optional

from . import __version__
from .ids import ulid
from .storage.db import utc_now

GENESIS_HASH = "0" * 64
BLOB_THRESHOLD = 16 * 1024
PREVIEW_CHARS = 400

HASHED_FIELDS = (
    "seq", "event_id", "agent_id", "ts", "source", "kind", "session_id", "turn_index", "author",
    "payload", "model", "provider", "agent_version", "hermes_version", "parent_event_id", "prev_hash",
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def compute_hash(row: dict) -> str:
    material = canonical_json({field: row[field] for field in HASHED_FIELDS})
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def hermes_version() -> Optional[str]:
    try:
        from hermes_cli import __version__ as version
        return str(version)
    except Exception:
        return None


@dataclass
class VerifyResult:
    ok: bool
    events: int
    blobs_checked: int
    bad_seq: Optional[int] = None
    reason: str = ""


class Ledger:
    def __init__(self, conn: sqlite3.Connection, agent_id: str):
        self.conn = conn
        self.agent_id = agent_id
        self._hermes_version = hermes_version()

    # -- blobs ---------------------------------------------------------------

    def put_blob(self, data: bytes | str) -> str:
        raw = data.encode("utf-8") if isinstance(data, str) else data
        sha = hashlib.sha256(raw).hexdigest()
        self.conn.execute(
            "INSERT OR IGNORE INTO blobs (sha256, size, encoding, content, created_at) VALUES (?, ?, ?, ?, ?)",
            (sha, len(raw), "zlib", zlib.compress(raw, 6), utc_now()),
        )
        return sha

    def get_blob(self, sha: str) -> Optional[bytes]:
        row = self.conn.execute("SELECT encoding, content FROM blobs WHERE sha256 = ?", (sha,)).fetchone()
        if row is None:
            return None
        return zlib.decompress(row["content"]) if row["encoding"] == "zlib" else bytes(row["content"])

    def offload(self, value: Any) -> Any:
        """Reemplaza recursivamente valores grandes por referencias a blobs."""
        if isinstance(value, str):
            if len(value) <= BLOB_THRESHOLD:
                return value
            return {"$blob": self.put_blob(value), "size": len(value), "preview": value[:PREVIEW_CHARS]}
        if isinstance(value, dict):
            if len(canonical_json(value)) <= BLOB_THRESHOLD:
                return value
            return {key: self.offload(item) for key, item in value.items()}
        if isinstance(value, list):
            if len(canonical_json(value)) <= BLOB_THRESHOLD:
                return value
            return [self.offload(item) for item in value]
        return value

    # -- eventos -------------------------------------------------------------

    def append(
        self, source: str, kind: str, payload: dict, *, session_id: Optional[str] = None,
        turn_index: Optional[int] = None, author: Optional[dict] = None, model: Optional[str] = None,
        provider: Optional[str] = None, parent_event_id: Optional[str] = None, ts: Optional[str] = None,
    ) -> dict:
        """Agrega un evento. BEGIN IMMEDIATE serializa a varios procesos escribiendo a la vez."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            row = self.insert_in_transaction(
                source, kind, payload, session_id=session_id, turn_index=turn_index, author=author,
                model=model, provider=provider, parent_event_id=parent_event_id, ts=ts,
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        return row

    def insert_in_transaction(
        self, source: str, kind: str, payload: dict, *, session_id: Optional[str] = None,
        turn_index: Optional[int] = None, author: Optional[dict] = None, model: Optional[str] = None,
        provider: Optional[str] = None, parent_event_id: Optional[str] = None, ts: Optional[str] = None,
    ) -> dict:
        """Como ``append`` pero dentro de una transacción ya abierta por el llamador."""
        body = canonical_json(self.offload(payload))
        last = self.conn.execute("SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        row = {
            "seq": (last["seq"] + 1) if last else 1,
            "event_id": ulid(),
            "agent_id": self.agent_id,
            "ts": ts or utc_now(),
            "source": source,
            "kind": kind,
            "session_id": session_id or None,
            "turn_index": turn_index,
            "author": canonical_json(author) if author else None,
            "payload": body,
            "model": model or None,
            "provider": provider or None,
            "agent_version": __version__,
            "hermes_version": self._hermes_version,
            "parent_event_id": parent_event_id,
            "prev_hash": last["hash"] if last else GENESIS_HASH,
        }
        row["hash"] = compute_hash(row)
        columns = ", ".join(row)
        placeholders = ", ".join("?" for _ in row)
        self.conn.execute(f"INSERT INTO events ({columns}) VALUES ({placeholders})", tuple(row.values()))
        return row

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]

    def tail(self, n: int = 10) -> list[sqlite3.Row]:
        rows = self.conn.execute("SELECT * FROM events ORDER BY seq DESC LIMIT ?", (n,)).fetchall()
        return list(reversed(rows))

    def iter_events(self) -> Iterator[sqlite3.Row]:
        yield from self.conn.execute("SELECT * FROM events ORDER BY seq")

    def verify(self) -> VerifyResult:
        prev_hash, expected_seq, events, blobs = GENESIS_HASH, 1, 0, 0
        for row in self.iter_events():
            data = dict(row)
            if data["seq"] != expected_seq:
                return VerifyResult(False, events, blobs, data["seq"], f"falta el evento {expected_seq}")
            if data["prev_hash"] != prev_hash:
                return VerifyResult(False, events, blobs, data["seq"], "eslabón roto: prev_hash no coincide")
            if compute_hash(data) != data["hash"]:
                return VerifyResult(False, events, blobs, data["seq"], "el contenido no coincide con su hash")
            for sha in _blob_refs(json.loads(data["payload"])):
                raw = self.get_blob(sha)
                if raw is None or hashlib.sha256(raw).hexdigest() != sha:
                    return VerifyResult(False, events, blobs, data["seq"], f"blob {sha[:12]} ausente o alterado")
                blobs += 1
            prev_hash, expected_seq, events = data["hash"], expected_seq + 1, events + 1
        return VerifyResult(True, events, blobs)


def _blob_refs(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        if "$blob" in value and isinstance(value["$blob"], str):
            yield value["$blob"]
        for item in value.values():
            yield from _blob_refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from _blob_refs(item)
