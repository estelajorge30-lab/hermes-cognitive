"""Índice léxico (FTS5) sobre threads, episodios, items y entidades."""

from __future__ import annotations

import sqlite3

from .textutil import fts_query


def upsert(conn: sqlite3.Connection, owner_type: str, owner_id: str, text: str) -> None:
    row = conn.execute("SELECT fts_rowid FROM fts_docs WHERE owner_id = ?", (owner_id,)).fetchone()
    if row:
        conn.execute("DELETE FROM memory_fts WHERE rowid = ?", (row["fts_rowid"],))
        conn.execute("DELETE FROM fts_docs WHERE owner_id = ?", (owner_id,))
    if text and text.strip():
        cur = conn.execute("INSERT INTO memory_fts (owner_type, owner_id, text) VALUES (?, ?, ?)",
                           (owner_type, owner_id, text))
        conn.execute("INSERT INTO fts_docs (owner_id, fts_rowid) VALUES (?, ?)", (owner_id, cur.lastrowid))


def search(conn: sqlite3.Connection, query: str, *, limit: int = 50, owner_types: tuple = ()) -> list[tuple]:
    """[(owner_type, owner_id, score)] con score > 0, mayor = mejor."""
    match = fts_query(query)
    if not match:
        return []
    sql = "SELECT owner_type, owner_id, bm25(memory_fts) AS rank FROM memory_fts WHERE memory_fts MATCH ?"
    params: list = [match]
    if owner_types:
        sql += f" AND owner_type IN ({', '.join('?' for _ in owner_types)})"
        params += list(owner_types)
    try:
        rows = conn.execute(sql + " ORDER BY rank LIMIT ?", params + [limit]).fetchall()
    except sqlite3.OperationalError:
        return []
    return [(r["owner_type"], r["owner_id"], -float(r["rank"])) for r in rows]
