"""Importador histórico (F0.8): sesiones de ``state.db`` de Hermes → ledger.

Solo lectura sobre ``state.db``. Idempotente: un cursor por (base, sesión) recuerda el último
mensaje importado. El evento guarda ``ts`` = cuándo lo supo el ledger y ``occurred_at`` = cuándo
ocurrió de verdad; así no se falsea la historia.

No importa:
- mensajes sintéticos de resumen de Hermes (``_compressed_summary``)
- sesiones que el provider ya capturó en vivo (estarían duplicadas)
- el último turno de una sesión activa reciente (puede estar a medias)
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from .store import Store
from .storage.db import utc_now

ACTIVE_GRACE_SECONDS = 600


@dataclass
class ImportReport:
    source: str
    sessions_seen: int = 0
    sessions_imported: int = 0
    sessions_skipped_live: int = 0
    turns: int = 0
    messages: int = 0
    dry_run: bool = False
    notes: list = field(default_factory=list)


def _iso(epoch: Optional[float]) -> Optional[str]:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _maybe_json(text: Optional[str]):
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return text


def _message(row: sqlite3.Row) -> dict:
    msg = {"role": row["role"], "occurred_at": _iso(row["timestamp"]), "source_message_id": row["id"]}
    for key in ("content", "tool_call_id", "tool_name", "reasoning", "finish_reason"):
        if row[key] not in (None, ""):
            msg[key] = row[key]
    tool_calls = _maybe_json(row["tool_calls"])
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def _turns(messages: list[dict]) -> Iterator[list[dict]]:
    """Agrupa: cada mensaje de usuario abre un turno; lo previo al primero va solo."""
    turn: list[dict] = []
    for msg in messages:
        if msg["role"] == "user" and turn:
            yield turn
            turn = []
        turn.append(msg)
    if turn:
        yield turn


def import_state_db(store: Store, source: Path, *, dry_run: bool = False) -> ImportReport:
    source = source.expanduser().resolve()
    report = ImportReport(source=str(source), dry_run=dry_run)
    src = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    conn, ledger, now = store.conn, store.ledger, time.time()
    try:
        sessions = src.execute(
            "SELECT id, source, model, title, started_at, ended_at, end_reason, parent_session_id, "
            "profile_name, last_activity_at FROM sessions ORDER BY started_at"
        ).fetchall()
        for session in sessions:
            report.sessions_seen += 1
            sid = session["id"]
            if conn.execute("SELECT 1 FROM events WHERE session_id = ? AND source = 'turn' LIMIT 1",
                            (sid,)).fetchone():
                report.sessions_skipped_live += 1
                continue
            cursor = conn.execute(
                "SELECT last_message_id FROM import_cursor WHERE source_key = ? AND session_id = ?",
                (str(source), sid),
            ).fetchone()
            last_id = cursor["last_message_id"] if cursor else 0
            rows = src.execute(
                "SELECT * FROM messages WHERE session_id = ? AND id > ? AND _compressed_summary = 0 ORDER BY id",
                (sid, last_id),
            ).fetchall()
            if not rows:
                continue
            turns = list(_turns([_message(r) for r in rows]))
            active = session["ended_at"] is None and (now - (session["last_activity_at"] or rows[-1]["timestamp"])) < ACTIVE_GRACE_SECONDS
            if active and len(turns) > 1:
                turns = turns[:-1]
                report.notes.append(f"{sid}: sesión activa, último turno pendiente")
            elif active:
                report.notes.append(f"{sid}: sesión activa con un solo turno, se importa después")
                continue
            report.sessions_imported += 1
            report.turns += len(turns)
            report.messages += sum(len(t) for t in turns)
            if dry_run:
                continue
            # Una transacción por sesión: eventos y cursor avanzan juntos o no avanzan.
            conn.execute("BEGIN IMMEDIATE")
            try:
                _write_session(ledger, conn, source, session, turns, first_time=last_id == 0)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
    finally:
        src.close()
    return report


def _write_session(ledger, conn: sqlite3.Connection, source: Path, session: sqlite3.Row,
                   turns: list[list[dict]], *, first_time: bool) -> None:
    sid = session["id"]
    if first_time:
        ledger.insert_in_transaction("import", "session_imported", {
            "source_db": str(source), "hermes_source": session["source"], "model": session["model"],
            "title": session["title"], "started_at": _iso(session["started_at"]),
            "ended_at": _iso(session["ended_at"]), "end_reason": session["end_reason"],
            "parent_session_id": session["parent_session_id"], "profile_name": session["profile_name"],
        }, session_id=sid, model=session["model"])
    for turn in turns:
        user = next((m.get("content") for m in turn if m["role"] == "user"), None)
        final = next((m.get("content") for m in reversed(turn) if m["role"] == "assistant" and m.get("content")), None)
        ledger.insert_in_transaction("import", "turn", {
            "user": user, "assistant": final, "messages": turn,
            "tool_calls": sum(len(m.get("tool_calls") or []) for m in turn),
            "occurred_at": turn[0]["occurred_at"],
        }, session_id=sid, model=session["model"])
    conn.execute(
        "INSERT INTO import_cursor (source_key, session_id, last_message_id, updated_at) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(source_key, session_id) DO UPDATE SET last_message_id = excluded.last_message_id, "
        "updated_at = excluded.updated_at",
        (str(source), sid, turns[-1][-1]["source_message_id"], utc_now()),
    )
