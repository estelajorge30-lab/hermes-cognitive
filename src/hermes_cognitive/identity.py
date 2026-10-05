"""Identidad mínima (A7, §45): la entidad existe desde el primer evento.

Política de continuidad, fijada desde el día 1 aunque forks y restores se implementen en F3:
- continuación: conserva ``agent_id``
- fork: recibe un ``agent_id`` nuevo con ``parent_agent_id`` = el original y el mismo ``lineage_id``
"""

from __future__ import annotations

import sqlite3
from typing import Optional

from . import __version__
from .ids import ulid
from .ledger import Ledger
from .storage.db import utc_now

CONTINUITY_POLICY = {
    "continuation": "keeps agent_id",
    "fork": "new agent_id, parent_agent_id = original, same lineage_id",
    "restore": "explicit event recording lost experience (F3)",
}


def current_agent(conn: sqlite3.Connection) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM agents WHERE canonical = 1 ORDER BY created_at LIMIT 1"
    ).fetchone()


def ensure_agent(conn: sqlite3.Connection) -> str:
    """Devuelve el agent_id canónico; lo crea (con su evento génesis) si no existe."""
    agent = current_agent(conn)
    if agent is not None:
        return agent["agent_id"]
    conn.execute("BEGIN IMMEDIATE")
    try:
        agent = current_agent(conn)
        if agent is not None:
            conn.execute("COMMIT")
            return agent["agent_id"]
        agent_id, lineage_id = ulid(), ulid()
        conn.execute(
            "INSERT INTO agents (agent_id, lineage_id, canonical, created_at) VALUES (?, ?, 1, ?)",
            (agent_id, lineage_id, utc_now()),
        )
        # Misma transacción: el génesis es siempre el primer evento del ledger.
        Ledger(conn, agent_id).insert_in_transaction(
            "system", "genesis",
            {"agent_id": agent_id, "lineage_id": lineage_id, "plugin_version": __version__,
             "continuity_policy": CONTINUITY_POLICY},
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return agent_id
