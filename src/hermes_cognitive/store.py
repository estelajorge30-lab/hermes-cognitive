"""Punto de acceso al almacén de un perfil: conexión migrada + entidad + ledger."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from . import paths
from .identity import ensure_agent
from .ledger import Ledger
from .storage.db import open_store


@dataclass
class Store:
    conn: sqlite3.Connection
    agent_id: str
    ledger: Ledger
    path: Path

    def close(self) -> None:
        self.conn.close()


def open_for_home(hermes_home: Optional[Union[str, Path]] = None) -> Store:
    path = paths.db_path(hermes_home)
    conn = open_store(path)
    agent_id = ensure_agent(conn)
    return Store(conn=conn, agent_id=agent_id, ledger=Ledger(conn, agent_id), path=path)
