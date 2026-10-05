"""Percepción por turno: anota cada evento de turno (gate + fronteras) y decide cuándo procesar.

El procesamiento cognitivo (1 llamada LLM) no corre por turno sino por *tramo*: se dispara cuando
probablemente terminó un episodio, cuando se acumularon varios turnos sin procesar, o al terminar
la sesión. Así el costo queda por debajo de +1 llamada por turno no trivial (§47–§49).
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Optional

from . import boundaries, jobs, salience
from .storage.db import utc_now

BATCH_TURNS = 4
BOUNDARY_THRESHOLD = 0.6
TURN_KINDS = ("turn",)


@dataclass
class Annotation:
    event_id: str
    seq: int
    session_id: Optional[str]
    occurred_at: str
    salience: str
    reasons: list
    boundary: boundaries.Boundary


def occurred_at(row: sqlite3.Row, payload: dict) -> str:
    return payload.get("occurred_at") or row["ts"]


def annotate(conn: sqlite3.Connection, row: sqlite3.Row) -> Optional[Annotation]:
    """Anota un evento de turno si no lo estaba. Devuelve ``None`` si ya existía o no es turno."""
    if row["kind"] not in TURN_KINDS:
        return None
    if conn.execute("SELECT 1 FROM turn_annotations WHERE event_id = ?", (row["event_id"],)).fetchone():
        return None
    payload = json.loads(row["payload"])
    user, assistant = _text(payload.get("user")), _text(payload.get("assistant"))
    when = occurred_at(row, payload)
    previous = conn.execute(
        "SELECT occurred_at FROM turn_annotations WHERE session_id IS ? AND seq < ? ORDER BY seq DESC LIMIT 1",
        (row["session_id"], row["seq"]),
    ).fetchone()
    open_loops = conn.execute(
        "SELECT COUNT(*) FROM memory_items mi JOIN episodes e ON e.episode_id = mi.episode_id "
        "WHERE e.session_id IS ? AND mi.status = 'open'", (row["session_id"],),
    ).fetchone()[0]
    gate = salience.assess(user, assistant, int(payload.get("tool_calls") or 0))
    bound = boundaries.assess(user, occurred_at=when, previous_at=previous["occurred_at"] if previous else None,
                              open_loops=open_loops)
    conn.execute(
        "INSERT INTO turn_annotations (event_id, seq, session_id, occurred_at, salience, salience_reasons, "
        "p_end_episode, p_end_session, p_thread_change, boundary_signals, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (row["event_id"], row["seq"], row["session_id"], when, gate.level, json.dumps(gate.reasons),
         bound.p_end_episode, bound.p_end_session, bound.p_thread_change, json.dumps(bound.signals), utc_now()),
    )
    return Annotation(row["event_id"], row["seq"], row["session_id"], when, gate.level, gate.reasons, bound)


def should_process(conn: sqlite3.Connection, note: Annotation) -> bool:
    if note.salience == "skip" and note.boundary.p_end_episode < BOUNDARY_THRESHOLD:
        return False
    pending = conn.execute(
        "SELECT COUNT(*) FROM turn_annotations WHERE session_id IS ? AND processed_at IS NULL AND salience != 'skip'",
        (note.session_id,),
    ).fetchone()[0]
    b = note.boundary
    return (pending >= BATCH_TURNS or b.p_end_episode >= BOUNDARY_THRESHOLD
            or b.p_thread_change >= BOUNDARY_THRESHOLD
            or bool({"long_inactivity", "day_change"} & set(b.signals)))


def request_processing(conn: sqlite3.Connection, session_id: Optional[str], *, final: bool = False) -> bool:
    return jobs.enqueue(conn, "process_session", {"session_id": session_id, "final": final},
                        dedupe_key=f"process:{session_id}")


def on_turn_event(conn: sqlite3.Connection, row: sqlite3.Row) -> bool:
    """Anota el turno; devuelve True si con él se encoló procesamiento."""
    note = annotate(conn, row)
    return bool(note and should_process(conn, note) and request_processing(conn, note.session_id))


def backfill(conn: sqlite3.Connection) -> dict:
    """Anota los turnos que no tienen anotación (importados, o de antes de F1) y encola sus sesiones."""
    rows = conn.execute(
        "SELECT e.* FROM events e LEFT JOIN turn_annotations t ON t.event_id = e.event_id "
        "WHERE e.kind = 'turn' AND t.event_id IS NULL ORDER BY e.seq"
    ).fetchall()
    sessions = set()
    for row in rows:
        if annotate(conn, row):
            sessions.add(row["session_id"])
    queued = sum(1 for sid in sessions if request_processing(conn, sid, final=True))
    return {"annotated": len(rows), "sessions": len(sessions), "queued": queued}


def _text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and "preview" in value:
        return value["preview"]
    if isinstance(value, list):
        return " ".join(_text(v.get("text") if isinstance(v, dict) else v) for v in value)
    return "" if value is None else str(value)
