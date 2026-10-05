"""Herramientas del modelo (F1.12). Solo dos, para respetar el núcleo estrecho de Hermes."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from . import paths, threads
from .retrieval import Retriever, _public_status
from .storage.db import connect

RECALL = {
    "name": "cog_recall",
    "description": (
        "Busca en la memoria de largo plazo de la entidad (conversaciones de días, meses o años atrás): "
        "decisiones, conclusiones, pendientes, preferencias, ideas y episodios, con su fecha y evidencia. "
        "Úsala cuando Jorge pregunte por algo pasado ('¿dónde estábamos con X?', '¿qué decidimos sobre Y?', "
        "'¿cómo llegamos a Z?') o cuando recordar el pasado cambie tu respuesta. No hace falta para lo que ya "
        "está en esta conversación."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Qué recordar, en lenguaje natural"},
            "mode": {"type": "string", "enum": ["auto", "status", "history", "decisions", "pending", "facts"],
                     "description": "auto deduce la intención; status = estado de un thread (concluido, pendiente)"},
            "thread_id": {"type": "string", "description": "Opcional: limitar a un thread (id de cog_threads)"},
            "as_of": {"type": "string", "description": "Opcional: recordar como se sabía en esa fecha ISO"},
            "deep": {"type": "boolean", "description": "Búsqueda más amplia con reordenamiento por modelo (más lenta)"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20},
        },
        "required": ["query"],
    },
}

THREADS = {
    "name": "cog_threads",
    "description": (
        "Lista las líneas de trabajo (threads) que la entidad sigue a lo largo del tiempo, con estado "
        "(ACTIVE, PARKED, DORMANT, RESOLVED, REOPENED), última actividad y pendientes abiertos. Úsala para "
        "'¿qué estamos investigando?' o '¿qué dejamos sin resolver?'."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["all", "ACTIVE", "PARKED", "DORMANT", "RESOLVED", "REOPENED"]},
            "with_pending": {"type": "boolean", "description": "Incluir los pendientes abiertos de cada thread"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50},
        },
    },
}

SCHEMAS = [RECALL, THREADS]
NAMES = {s["name"] for s in SCHEMAS}


def handle(tool_name: str, args: Dict[str, Any], *, hermes_home: Optional[str]) -> str:
    db = paths.db_path(hermes_home)
    conn = connect(db)
    try:
        if tool_name == "cog_recall":
            retriever = Retriever(conn, db_key=str(db), hermes_home=hermes_home)
            result = retriever.recall(str(args.get("query") or ""), mode=args.get("mode") or "auto",
                                      thread=args.get("thread_id"), limit=int(args.get("limit") or 8),
                                      as_of=args.get("as_of"), deep=bool(args.get("deep")))
            return json.dumps(result, ensure_ascii=False, default=str)
        if tool_name == "cog_threads":
            rows = threads.list_threads(conn, status=args.get("status"), limit=int(args.get("limit") or 20))
            retriever = Retriever(conn, db_key=str(db), hermes_home=hermes_home, use_vectors=False)
            out = []
            for row in rows:
                entry = {"thread_id": row["thread_id"], "title": row["title"], "status": row["status"],
                         "summary": row["summary"], "first_active_at": row["first_active_at"],
                         "last_active_at": row["last_active_at"], "episodes": row["episode_count"]}
                if args.get("with_pending", True):
                    entry["pending"] = _public_status(retriever.thread_status(row["thread_id"]))["pending"]
                out.append(entry)
            return json.dumps({"threads": out}, ensure_ascii=False, default=str)
        return json.dumps({"error": f"herramienta desconocida: {tool_name}"})
    finally:
        conn.close()
