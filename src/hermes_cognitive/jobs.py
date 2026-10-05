"""Cola durable de trabajo cognitivo (en la misma base SQLite).

Varios procesos pueden compartirla (CLI, gateway, cron): un trabajo se toma con un *lease*; si
el proceso muere, el lease vence y otro lo retoma. ``dedupe_key`` evita encolar dos veces lo
mismo mientras está pendiente.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Optional

from .storage.db import utc_now

# Lease corto + renovación mientras el trabajo corre (``Heartbeat``): si el proceso muere a mitad
# de una llamada LLM, otro lo retoma en minutos y no en horas.
LEASE_SECONDS = 120
RENEW_EVERY_SECONDS = 30
MAX_ATTEMPTS = 3


def _later(seconds: int) -> str:
    when = datetime.now(timezone.utc) + timedelta(seconds=seconds)
    return when.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def enqueue(conn: sqlite3.Connection, kind: str, payload: dict, *, dedupe_key: Optional[str] = None) -> bool:
    now = utc_now()
    try:
        conn.execute(
            "INSERT INTO cog_jobs (kind, dedupe_key, payload, status, created_at, updated_at) "
            "VALUES (?, ?, ?, 'pending', ?, ?)",
            (kind, dedupe_key, json.dumps(payload, ensure_ascii=False), now, now),
        )
        return True
    except sqlite3.IntegrityError:
        return False  # ya hay uno igual pendiente o corriendo


def claim(conn: sqlite3.Connection, kinds: Optional[tuple] = None) -> Optional[dict]:
    """Toma el trabajo más antiguo disponible (pendiente, o corriendo con lease vencido)."""
    now = utc_now()
    conn.execute("BEGIN IMMEDIATE")
    try:
        sql = ("SELECT * FROM cog_jobs WHERE (status = 'pending' OR (status = 'running' AND lease_until < ?)) "
               "AND attempts < ?")
        params: list = [now, MAX_ATTEMPTS]
        if kinds:
            sql += f" AND kind IN ({', '.join('?' for _ in kinds)})"
            params.extend(kinds)
        row = conn.execute(sql + " ORDER BY id LIMIT 1", params).fetchone()
        if row is None:
            conn.execute("COMMIT")
            return None
        conn.execute(
            "UPDATE cog_jobs SET status = 'running', attempts = attempts + 1, lease_until = ?, updated_at = ? "
            "WHERE id = ?", (_later(LEASE_SECONDS), now, row["id"]),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    job = dict(row)
    job["payload"] = json.loads(job["payload"])
    job["attempts"] += 1
    return job


def complete(conn: sqlite3.Connection, job_id: int) -> None:
    conn.execute("UPDATE cog_jobs SET status = 'done', lease_until = NULL, updated_at = ? WHERE id = ?",
                 (utc_now(), job_id))


def fail(conn: sqlite3.Connection, job_id: int, error: str, *, retry: bool = True) -> None:
    row = conn.execute("SELECT attempts FROM cog_jobs WHERE id = ?", (job_id,)).fetchone()
    final = not retry or (row and row["attempts"] >= MAX_ATTEMPTS)
    conn.execute(
        "UPDATE cog_jobs SET status = ?, last_error = ?, lease_until = NULL, updated_at = ? WHERE id = ?",
        ("failed" if final else "pending", error[:2000], utc_now(), job_id),
    )


def renew(conn: sqlite3.Connection, job_id: int) -> None:
    conn.execute("UPDATE cog_jobs SET lease_until = ?, updated_at = ? WHERE id = ? AND status = 'running'",
                 (_later(LEASE_SECONDS), utc_now(), job_id))


class Heartbeat:
    """Renueva el lease de un trabajo desde otro hilo (con su propia conexión) mientras corre."""

    def __init__(self, db_path: str, job_id: int):
        import threading
        self._db_path, self._job_id = db_path, job_id
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"cog-job-{job_id}-heartbeat", daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(2)

    def _run(self) -> None:
        from .storage.db import connect
        conn = connect(self._db_path)
        try:
            while not self._stop.wait(RENEW_EVERY_SECONDS):
                renew(conn, self._job_id)
        finally:
            conn.close()


def release(conn: sqlite3.Connection, job_id: int) -> None:
    """Devuelve el trabajo a la cola sin contar el intento (faltaba un recurso, no falló el trabajo)."""
    conn.execute("UPDATE cog_jobs SET status = 'pending', attempts = MAX(0, attempts - 1), lease_until = NULL, "
                 "updated_at = ? WHERE id = ?", (utc_now(), job_id))


def counts(conn: sqlite3.Connection) -> dict:
    return {row["status"]: row["n"] for row in
            conn.execute("SELECT status, COUNT(*) AS n FROM cog_jobs GROUP BY status")}
