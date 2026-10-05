"""Grafo semántico temporal (§17, §59): aristas con vigencia, confianza, evidencia y autor."""

from __future__ import annotations

import json
import sqlite3
from typing import Iterable, Optional

from .ids import ulid
from .provenance import insert_derived


def add_edge(conn: sqlite3.Connection, prov: dict, source: tuple, relation: str, target: tuple, *,
             evidence: list, valid_from: str, confidence: float = 0.8) -> Optional[str]:
    """Agrega una arista vigente si no existe ya la misma (fuente, relación, destino)."""
    if source[1] == target[1]:
        return None
    exists = conn.execute(
        "SELECT edge_id FROM edges WHERE source_id = ? AND relation = ? AND target_id = ? AND valid_to IS NULL",
        (source[1], relation, target[1]),
    ).fetchone()
    if exists:
        return exists["edge_id"]
    edge_id = "ed_" + ulid()
    insert_derived(conn, "edges", {
        "edge_id": edge_id, "source_type": source[0], "source_id": source[1], "relation": relation,
        "target_type": target[0], "target_id": target[1], "valid_from": valid_from, "confidence": confidence,
        "source_event_ids": evidence, **prov,
    })
    return edge_id


def neighbors(conn: sqlite3.Connection, node_ids: Iterable[str], *, relations: Optional[Iterable[str]] = None,
              as_of: Optional[str] = None, limit: int = 200) -> list[sqlite3.Row]:
    """Aristas vigentes (en ``as_of`` si se pide) que tocan alguno de los nodos, en ambos sentidos."""
    ids = list(dict.fromkeys(node_ids))
    if not ids:
        return []
    marks = ", ".join("?" for _ in ids)
    sql = f"SELECT * FROM edges WHERE (source_id IN ({marks}) OR target_id IN ({marks}))"
    params: list = ids + ids
    if relations:
        rels = list(relations)
        sql += f" AND relation IN ({', '.join('?' for _ in rels)})"
        params += rels
    if as_of:
        sql += " AND valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)"
        params += [as_of, as_of]
    else:
        sql += " AND valid_to IS NULL"
    return conn.execute(sql + " ORDER BY valid_from DESC LIMIT ?", params + [limit]).fetchall()


def other_end(edge: sqlite3.Row, node_id: str) -> tuple[str, str]:
    if edge["source_id"] == node_id:
        return edge["target_type"], edge["target_id"]
    return edge["source_type"], edge["source_id"]


def evidence_of(edge: sqlite3.Row) -> list:
    return json.loads(edge["source_event_ids"])
