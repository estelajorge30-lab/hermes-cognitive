"""Thread manager (§6–§8): líneas de trabajo que atraviesan sesiones y años.

Estados: ACTIVE, PARKED, DORMANT, RESOLVED, REOPENED, MERGED, ARCHIVED. Retomar un thread
pausado, dormido o resuelto lo pasa a REOPENED (queda en la historia); volver a tocarlo lo deja
ACTIVE. Sin actividad por ``DORMANT_AFTER_DAYS`` pasa a DORMANT. Nada se borra.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from typing import Optional

from .storage.db import utc_now

STATUSES = ("ACTIVE", "PARKED", "DORMANT", "RESOLVED", "REOPENED", "MERGED", "ARCHIVED")
REOPENABLE = ("PARKED", "DORMANT", "RESOLVED")
DORMANT_AFTER_DAYS = 30


def set_status(conn: sqlite3.Connection, thread_id: str, status: str, *, reason: str, at: str,
               evidence: Optional[list] = None, created_by: str, merged_into: Optional[str] = None) -> bool:
    row = conn.execute("SELECT status FROM threads WHERE thread_id = ?", (thread_id,)).fetchone()
    if row is None or row["status"] == status:
        return False
    conn.execute("UPDATE threads SET status = ?, merged_into = COALESCE(?, merged_into), updated_at = ? "
                 "WHERE thread_id = ?", (status, merged_into, utc_now(), thread_id))
    conn.execute(
        "INSERT INTO thread_status_history (thread_id, from_status, to_status, reason, at, source_event_ids, created_by) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (thread_id, row["status"], status, reason, at, json.dumps(evidence or []), created_by),
    )
    return True


def touch(conn: sqlite3.Connection, thread_id: str, *, start: str, end: str, new_episode: bool,
          evidence: list, created_by: str) -> Optional[str]:
    """Registra actividad; devuelve el cambio de estado si lo hubo (p. ej. 'REOPENED')."""
    row = conn.execute("SELECT status, first_active_at, last_active_at FROM threads WHERE thread_id = ?",
                       (thread_id,)).fetchone()
    if row is None:
        return None
    first = min(filter(None, [row["first_active_at"], start]))
    last = max(filter(None, [row["last_active_at"], end]))
    conn.execute("UPDATE threads SET first_active_at = ?, last_active_at = ?, episode_count = episode_count + ?, "
                 "updated_at = ? WHERE thread_id = ?", (first, last, 1 if new_episode else 0, utc_now(), thread_id))
    if row["status"] in REOPENABLE:
        set_status(conn, thread_id, "REOPENED", reason=f"retomado tras estar {row['status']}", at=end,
                   evidence=evidence, created_by=created_by)
        return "REOPENED"
    if row["status"] == "REOPENED" and new_episode:
        reopened = conn.execute("SELECT at FROM thread_status_history WHERE thread_id = ? AND to_status = 'REOPENED' "
                                "ORDER BY id DESC LIMIT 1", (thread_id,)).fetchone()
        # Sigue "REOPENED" el resto de ese día; con actividad en días posteriores vuelve a ACTIVE.
        if reopened and _days_between(reopened["at"], end) >= 1:
            set_status(conn, thread_id, "ACTIVE", reason="actividad continua tras reabrirse", at=end,
                       evidence=evidence, created_by=created_by)
            return "ACTIVE"
    return None


def _days_between(a: str, b: str) -> float:
    da = datetime.fromisoformat(a.replace("Z", "+00:00"))
    db = datetime.fromisoformat(b.replace("Z", "+00:00"))
    return (db - da).total_seconds() / 86400


def maintain(conn: sqlite3.Connection, *, now: Optional[str] = None, created_by: str = "threads.maintain") -> int:
    """Pasa a DORMANT lo que lleva ``DORMANT_AFTER_DAYS`` sin actividad. ``now`` = tiempo de la vida, no del reloj."""
    now = now or utc_now()
    cutoff = (datetime.fromisoformat(now.replace("Z", "+00:00")) - timedelta(days=DORMANT_AFTER_DAYS))
    cutoff_s = cutoff.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    changed = 0
    for row in conn.execute("SELECT thread_id FROM threads WHERE status IN ('ACTIVE', 'REOPENED') "
                            "AND last_active_at < ?", (cutoff_s,)).fetchall():
        changed += set_status(conn, row["thread_id"], "DORMANT", reason=f"{DORMANT_AFTER_DAYS} días sin actividad",
                              at=now, created_by=created_by)
    return changed


def open_items(conn: sqlite3.Connection, thread_id: str, *, as_of: Optional[str] = None, limit: int = 20) -> list:
    sql = "SELECT * FROM memory_items WHERE thread_id = ? AND type IN ('question', 'unresolved', 'commitment')"
    params: list = [thread_id]
    if as_of:
        sql += " AND occurred_at <= ? AND (closed_at IS NULL OR closed_at > ?)"
        params += [as_of, as_of]
    else:
        sql += " AND status = 'open'"
    return conn.execute(sql + " ORDER BY occurred_at LIMIT ?", params + [limit]).fetchall()


def list_threads(conn: sqlite3.Connection, *, status: Optional[str] = None, limit: int = 20) -> list:
    if status and status.upper() != "ALL":
        return conn.execute("SELECT * FROM threads WHERE status = ? ORDER BY last_active_at DESC LIMIT ?",
                            (status.upper(), limit)).fetchall()
    return conn.execute("SELECT * FROM threads WHERE status != 'MERGED' ORDER BY last_active_at DESC LIMIT ?",
                        (limit,)).fetchall()


def resolve(conn: sqlite3.Connection, thread_id: str) -> str:
    """Sigue la cadena de fusiones hasta el thread vigente."""
    seen = set()
    while thread_id not in seen:
        seen.add(thread_id)
        row = conn.execute("SELECT merged_into FROM threads WHERE thread_id = ?", (thread_id,)).fetchone()
        if not row or not row["merged_into"]:
            break
        thread_id = row["merged_into"]
    return thread_id
