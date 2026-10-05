"""Procedencia obligatoria (A5, §18, invariantes 1 y 9).

Toda escritura de conocimiento *derivado* (episodios, creencias, aristas…, desde F1) pasa por
``insert_derived``, que rechaza la fila si le falta procedencia. Así no puede existir "el
agente cree X pero no sabemos por qué".
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Dict

REQUIRED = ("agent_id", "source_event_ids", "created_by", "created_at")
# Lo que interpretó un LLM debe decir qué modelo lo interpretó.
REQUIRED_IF_LLM = ("model", "provider")


class ProvenanceError(ValueError):
    pass


def validate(row: Dict[str, Any]) -> None:
    missing = [key for key in REQUIRED if row.get(key) in (None, "", [])]
    if str(row.get("created_by", "")).startswith("llm:"):
        missing += [key for key in REQUIRED_IF_LLM if row.get(key) in (None, "")]
    if missing:
        raise ProvenanceError(f"falta procedencia: {', '.join(missing)}")
    sources = row["source_event_ids"]
    if isinstance(sources, str):
        sources = json.loads(sources)
    if not isinstance(sources, list) or not sources:
        raise ProvenanceError("source_event_ids debe ser una lista no vacía de eventos del ledger")


def insert_derived(conn: sqlite3.Connection, table: str, row: Dict[str, Any]) -> None:
    validate(row)
    sources = row["source_event_ids"]
    if isinstance(sources, str):
        sources = json.loads(sources)
    placeholders = ", ".join("?" for _ in sources)
    found = conn.execute(f"SELECT COUNT(*) FROM events WHERE event_id IN ({placeholders})", sources).fetchone()[0]
    if found != len(set(sources)):
        raise ProvenanceError("source_event_ids apunta a eventos que no existen en el ledger")
    values = {k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in row.items()}
    columns = ", ".join(values)
    conn.execute(f"INSERT INTO {table} ({columns}) VALUES ({', '.join('?' for _ in values)})",
                 tuple(values.values()))
