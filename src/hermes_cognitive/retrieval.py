"""Recuperación híbrida (§24–§25) y composición de contexto.

Candidatos de tres fuentes — léxica (FTS5), semántica (bge-m3) y grafo (entidades mencionadas →
episodios → items) — puntuados además por recencia, importancia y confianza. Entiende la
intención: "¿dónde estábamos con X?" no es una búsqueda, es el estado de un thread (concluido,
decidido, pendiente). Todo acepta ``as_of``: recordar *como se sabía* en un momento dado.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from . import embeddings, fts, graph, llm, threads, vectors
from .storage.db import utc_now
from .textutil import clip, normalize, tokens

INTENTS = {
    "status": r"(donde estabamos|en que quedamos|como vamos con|como va (lo de|el|la)|retom|sigamos con|seguimos con|"
              r"estado de|en que estamos|donde quedamos|que quedo de)",
    "history": r"(como (llegamos|nacio|surgio|empezo|evoluciono|cambio)|por que decidimos|historia de|de donde salio|"
               r"evolucion de|cuando empezamos|origen de)",
    "decisions": r"(que (decidimos|concluimos|elegimos|acordamos|habiamos (concluido|decidido|elegido)))",
    "pending": r"(pendiente|que (falta|nos falta|queda)|sin resolver|abandonamos|que dejamos)",
}
_INTENTS = {name: re.compile(p) for name, p in INTENTS.items()}
WEIGHTS = {"lex": 0.4, "vec": 0.4, "graph": 0.15, "recency": 0.1, "importance": 0.05, "confidence": 0.05}
RECENCY_HALF_LIFE_DAYS = 120
MIN_CONTEXT_SCORE = 0.2  # por debajo, mejor no inyectar nada que inyectar ruido
GRAPH_EXPANSION = 120    # episodios por entidades mencionadas, los más recientes
THREAD_EXPANSION = 40    # items recientes de cada thread que coincide
TITLE_WEIGHT = 0.8       # peso del calce título-consulta al elegir thread


@dataclass
class Hit:
    owner_type: str
    owner_id: str
    score: float
    row: dict
    features: dict = field(default_factory=dict)
    thread_title: Optional[str] = None

    @property
    def when(self) -> str:
        return self.row.get("occurred_at") or self.row.get("occurred_start") or self.row.get("last_active_at") or ""


def classify(query: str) -> str:
    text = normalize(query)
    for name in ("status", "history", "decisions", "pending"):
        if _INTENTS[name].search(text):
            return name
    return "facts"


def _parse(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


class Retriever:
    def __init__(self, conn: sqlite3.Connection, *, db_key: str, hermes_home: Optional[str] = None,
                 use_vectors: bool = True):
        self.conn = conn
        self.db_key = db_key
        self.home = hermes_home
        self.use_vectors = use_vectors and embeddings.load_config(hermes_home)["embedding_backend"] == "ollama"
        self.model = embeddings.load_config(hermes_home)["embedding_model"]
        self._qcache: dict = {}

    # -- piezas ----------------------------------------------------------------

    def _query_vector(self, query: str) -> Optional[bytes]:
        if not self.use_vectors:
            return None
        if query not in self._qcache:
            self._qcache[query] = vectors.embed_query(query, self.home)
        return self._qcache[query]

    def _row(self, owner_type: str, owner_id: str) -> Optional[dict]:
        table, key = {"item": ("memory_items", "item_id"), "episode": ("episodes", "episode_id"),
                      "thread": ("threads", "thread_id"), "entity": ("entities", "entity_id")}[owner_type]
        row = self.conn.execute(f"SELECT * FROM {table} WHERE {key} = ?", (owner_id,)).fetchone()
        return dict(row) if row else None

    def _visible(self, owner_type: str, row: dict, as_of: Optional[str], exclude_session: Optional[str]) -> bool:
        if owner_type == "episode":
            if row["status"] == "superseded" or (as_of and row["occurred_start"] > as_of):
                return False
            return not (exclude_session and row["session_id"] == exclude_session)
        if owner_type == "item":
            if row["status"] == "superseded" or (as_of and row["occurred_at"] > as_of):
                return False
            if exclude_session:
                ep = self.conn.execute("SELECT session_id FROM episodes WHERE episode_id = ?", (row["episode_id"],)).fetchone()
                return not (ep and ep["session_id"] == exclude_session)
            return True
        if owner_type == "thread":
            return row["status"] != "MERGED" and not (as_of and (row["first_active_at"] or "") > as_of)
        return False

    def mentioned_entities(self, query: str) -> list[str]:
        """Entidades nombradas en la consulta. El FTS preselecciona candidatas (no se recorren todas
        las entidades de años de historia) y una regex de palabra completa confirma."""
        text = f" {normalize(query)} "
        candidates = [oid for _, oid, _ in fts.search(self.conn, query, limit=40, owner_types=("entity",))]
        if not candidates:
            return []
        found = []
        marks = ", ".join("?" for _ in candidates)
        for row in self.conn.execute(f"SELECT entity_id, norm_name, aliases FROM entities WHERE entity_id IN ({marks})",
                                     candidates):
            names = [row["norm_name"], *[normalize(a) for a in json.loads(row["aliases"] or "[]")]]
            if any(len(n) >= 3 and re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", text) for n in names):
                found.append(row["entity_id"])
        return found

    # -- búsqueda ----------------------------------------------------------------

    def search(self, query: str, *, as_of: Optional[str] = None, k: int = 10, exclude_session: Optional[str] = None,
               owner_types: tuple = ("item", "episode")) -> list[Hit]:
        features: dict = {}

        def feat(owner_type, owner_id, name, value):
            entry = features.setdefault((owner_type, owner_id), {})
            entry[name] = max(entry.get(name, 0.0), value)

        lexical = fts.search(self.conn, query, limit=60, owner_types=owner_types + ("thread",))
        top = max((s for *_, s in lexical), default=0.0) or 1.0
        for owner_type, owner_id, score in lexical:
            feat(owner_type, owner_id, "lex", score / top)

        qvec = self._query_vector(query)
        if qvec:
            for owner_type, owner_id, cos in vectors.search(self.conn, self.db_key, qvec, model=self.model, k=60,
                                                             owner_types=owner_types + ("thread",)):
                feat(owner_type, owner_id, "vec", min(1.0, max(0.0, (cos - 0.3) / 0.5)))

        # Grafo: episodios que mencionan entidades de la consulta (los más recientes primero) y sus items.
        entities = self.mentioned_entities(query)
        episode_ids = [graph.other_end(e, e["target_id"])[1] for e in graph.neighbors(
            self.conn, entities, relations=("MENTIONS",), as_of=as_of, limit=GRAPH_EXPANSION)]
        for episode_id in episode_ids:
            feat("episode", episode_id, "graph", 1.0)
        if episode_ids:
            marks = ", ".join("?" for _ in episode_ids)
            for item in self.conn.execute(f"SELECT item_id FROM memory_items WHERE episode_id IN ({marks})", episode_ids):
                feat("item", item["item_id"], "graph", 0.6)

        # Lo que pertenece a los threads que más coinciden sube un poco. Acotado a lo más reciente:
        # un thread de años puede tener miles de items y el costo por consulta no debe crecer con él.
        thread_scores = {oid: f.get("lex", 0) * 0.5 + f.get("vec", 0) * 0.5
                         for (ot, oid), f in features.items() if ot == "thread"}
        for thread_id, s in sorted(thread_scores.items(), key=lambda kv: -kv[1])[:2]:
            if s < 0.3:
                continue
            sql = "SELECT item_id FROM memory_items WHERE thread_id = ?"
            params: list = [thread_id]
            if as_of:
                sql += " AND occurred_at <= ?"
                params.append(as_of)
            for item in self.conn.execute(sql + " ORDER BY occurred_at DESC LIMIT ?", params + [THREAD_EXPANSION]):
                feat("item", item["item_id"], "graph", 0.4 * s)

        ref = _parse(as_of) if as_of else datetime.now(timezone.utc)
        weights = dict(WEIGHTS) if qvec else {**WEIGHTS, "lex": 0.7, "vec": 0.0}
        # Primero un puntaje barato (sin leer filas); solo los mejores candidatos se leen y puntúan completo.
        candidates = sorted(
            ((key, f) for key, f in features.items() if key[0] in owner_types),
            key=lambda kv: -sum(weights[n] * kv[1].get(n, 0.0) for n in ("lex", "vec", "graph")),
        )[: max(k * 8, 40)]
        hits = []
        for (owner_type, owner_id), f in candidates:
            row = self._row(owner_type, owner_id)
            if not row or not self._visible(owner_type, row, as_of, exclude_session):
                continue
            when = row.get("occurred_at") or row.get("occurred_start")
            days = max(0.0, (ref - _parse(when)).total_seconds() / 86400) if when else 365.0
            f["recency"] = math.exp(-math.log(2) * days / RECENCY_HALF_LIFE_DAYS)
            f["importance"] = row.get("importance") or 0.5
            f["confidence"] = row.get("confidence") or 0.5
            score = sum(weights[name] * f.get(name, 0.0) for name in weights)
            if owner_type == "item" and (row["status"] == "closed" and not (as_of and (row.get("closed_at") or "") > as_of)):
                score *= 0.7
            hits.append(Hit(owner_type, owner_id, round(score, 4), row, f))
        hits.sort(key=lambda h: -h.score)
        hits = hits[:k]
        for hit in hits:
            hit.thread_title = self._thread_title(hit)
        return hits

    def _thread_title(self, hit: Hit) -> Optional[str]:
        if hit.owner_type == "item" and hit.row.get("thread_id"):
            row = self.conn.execute("SELECT title FROM threads WHERE thread_id = ?", (hit.row["thread_id"],)).fetchone()
            return row["title"] if row else None
        if hit.owner_type == "episode":
            row = self.conn.execute("SELECT t.title FROM episode_threads et JOIN threads t ON t.thread_id = et.thread_id "
                                    "WHERE et.episode_id = ? ORDER BY et.role = 'primary' DESC LIMIT 1",
                                    (hit.owner_id,)).fetchone()
            return row["title"] if row else None
        return None

    def match_threads(self, query: str, *, as_of: Optional[str] = None, k: int = 3) -> list[tuple]:
        scores: dict = {}
        lexical = fts.search(self.conn, query, limit=30, owner_types=("thread",))
        top = max((s for *_, s in lexical), default=0.0) or 1.0
        for _, tid, s in lexical:
            scores[tid] = scores.get(tid, 0) + 0.5 * s / top
        qvec = self._query_vector(query)
        if qvec:
            for _, tid, cos in vectors.search(self.conn, self.db_key, qvec, model=self.model, k=10, owner_types=("thread",)):
                scores[tid] = scores.get(tid, 0) + 0.5 * min(1.0, max(0.0, (cos - 0.3) / 0.5))
        for hit in self.search(query, as_of=as_of, k=8):
            tid = hit.row.get("thread_id") if hit.owner_type == "item" else None
            if hit.owner_type == "episode":
                row = self.conn.execute("SELECT thread_id FROM episode_threads WHERE episode_id = ? AND role = 'primary'",
                                        (hit.owner_id,)).fetchone()
                tid = row["thread_id"] if row else None
            if tid:
                scores[tid] = scores.get(tid, 0) + 0.25 * hit.score
        # Cuánto calza el título con lo que se pregunta: entre threads parecidos ("memoria y embeddings"
        # vs. "embeddings y memoria (etapa 2)"), gana el que la consulta nombra mejor, no el que tiene
        # más items con palabras sueltas en común.
        query_tokens = set(tokens(query))
        for tid in list(scores):
            row = self.conn.execute("SELECT title FROM threads WHERE thread_id = ?", (tid,)).fetchone()
            title_tokens = set(tokens(row["title"])) if row else set()
            common = len(title_tokens & query_tokens)
            if common:
                precision, recall = common / len(title_tokens), common / max(1, len(query_tokens))
                scores[tid] += TITLE_WEIGHT * 2 * precision * recall / (precision + recall)
        out = []
        for tid, s in sorted(scores.items(), key=lambda kv: -kv[1]):
            tid = threads.resolve(self.conn, tid)
            row = self._row("thread", tid)
            if row and self._visible("thread", row, as_of, None) and tid not in [r["thread_id"] for r, _ in out]:
                out.append((row, round(s, 4)))
            if len(out) >= k:
                break
        return out

    # -- composición ---------------------------------------------------------------

    def thread_status(self, thread_id: str, *, as_of: Optional[str] = None, limit: int = 6) -> dict:
        """"¿Dónde estábamos?" (§8): concluido, decidido, pendiente y lo último que pasó."""
        row = self._row("thread", thread_id)
        time_filter, params = ("AND occurred_at <= ?", [as_of]) if as_of else ("", [])
        decided = self.conn.execute(
            f"SELECT * FROM memory_items WHERE thread_id = ? AND type IN ('decision', 'conclusion') "
            f"AND status != 'superseded' {time_filter} ORDER BY occurred_at DESC LIMIT ?",
            [thread_id, *params, limit]).fetchall()
        facts = self.conn.execute(
            f"SELECT * FROM memory_items WHERE thread_id = ? AND type IN ('fact', 'idea', 'hypothesis', 'preference', 'procedure') "
            f"AND status != 'superseded' {time_filter} ORDER BY importance DESC, occurred_at DESC LIMIT ?",
            [thread_id, *params, 4]).fetchall()
        last_episode = self.conn.execute(
            "SELECT e.* FROM episodes e JOIN episode_threads et ON et.episode_id = e.episode_id WHERE et.thread_id = ? "
            + ("AND e.occurred_start <= ? " if as_of else "") + "ORDER BY e.occurred_end DESC LIMIT 1",
            [thread_id, *params]).fetchone()
        return {
            "thread_id": thread_id, "title": row["title"], "status": row["status"], "summary": row["summary"],
            "last_active_at": row["last_active_at"],
            "decided": [dict(r) for r in decided],
            "pending": [dict(r) for r in threads.open_items(self.conn, thread_id, as_of=as_of, limit=limit)],
            "notes": [dict(r) for r in facts],
            "last_episode": dict(last_episode) if last_episode else None,
        }

    def history(self, thread_id: str, *, as_of: Optional[str] = None, limit: int = 12) -> list[dict]:
        rows = self.conn.execute(
            "SELECT e.* FROM episodes e JOIN episode_threads et ON et.episode_id = e.episode_id WHERE et.thread_id = ? "
            + ("AND e.occurred_start <= ? " if as_of else "") + "AND e.status != 'superseded' ORDER BY e.occurred_start LIMIT ?",
            [thread_id, *([as_of] if as_of else []), limit]).fetchall()
        return [dict(r) for r in rows]

    def context_block(self, query: str, *, session_id: Optional[str] = None, max_chars: int = 1800) -> tuple[str, int]:
        """Bloque para ``prefetch``: viaja en el mensaje de usuario, nunca en el system prompt."""
        intent = classify(query)
        lines, count, shown = [], 0, set()
        if intent in ("status", "pending", "decisions", "history"):
            for thread_row, score in self.match_threads(query, k=2)[:1 if intent != "pending" else 2]:
                if score < 0.2:
                    continue
                status = self.thread_status(thread_row["thread_id"])
                lines.extend(_format_status(status))
                shown_items = status["decided"] + status["pending"]
                shown.update(d["item_id"] for d in shown_items)
                shown.update(d["episode_id"] for d in shown_items if d.get("episode_id"))
                if status["last_episode"]:
                    shown.add(status["last_episode"]["episode_id"])
                count += 1 + len(status["decided"]) + len(status["pending"])
        hits = [h for h in self.search(query, k=8, exclude_session=session_id)
                if h.owner_id not in shown and h.score >= MIN_CONTEXT_SCORE][:6]
        if hits:
            lines.append("Recuerdos relacionados:")
            lines.extend("  • " + _format_hit(hit) for hit in hits)
            count += len(hits)
        if not count:
            return "", 0
        text = "Memoria de largo plazo (de conversaciones anteriores):\n" + "\n".join(lines)
        return clip(text, max_chars), count

    def recall(self, query: str, *, mode: str = "auto", thread: Optional[str] = None, limit: int = 8,
               as_of: Optional[str] = None, deep: bool = False) -> dict:
        intent = classify(query) if mode == "auto" else mode
        result: dict = {"intent": intent, "as_of": as_of or utc_now(), "threads": [], "results": []}
        candidates = [(self._row("thread", thread), 1.0)] if thread and self._row("thread", thread) else \
            self.match_threads(query, as_of=as_of, k=2)
        if intent in ("status", "pending", "decisions"):
            result["threads"] = [_public_status(self.thread_status(r["thread_id"], as_of=as_of))
                                 for r, s in candidates if s >= 0.15 or thread]
        elif intent == "history":
            for r, s in candidates[:1]:
                result["threads"].append({"thread_id": r["thread_id"], "title": r["title"],
                                          "episodes": [_public_episode(e) for e in self.history(r["thread_id"], as_of=as_of)]})
        hits = self.search(query, as_of=as_of, k=limit * (3 if deep else 1))
        if deep and hits:
            hits = self._rerank(query, hits)[:limit]
        result["results"] = [_public_hit(h) for h in hits[:limit]]
        return result

    def _rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        """Rerank con LLM (tarea cognitive_rerank) solo en búsquedas profundas."""
        listing = "\n".join(f"[{i}] {_format_hit(h)}" for i, h in enumerate(hits))
        try:
            res = llm.complete_structured(
                "cognitive_rerank",
                instructions="Ordena los recuerdos por relevancia para la consulta. Devuelve los índices del más al "
                             "menos relevante; omite los irrelevantes.",
                text=f"CONSULTA: {query}\n\nRECUERDOS:\n{listing}",
                json_schema={"type": "object", "required": ["order"],
                             "properties": {"order": {"type": "array", "items": {"type": "integer"}}}},
                schema_name="cognitive_rerank", purpose="rerank de recuerdos")
        except Exception:
            return hits
        order = [i for i in (res.parsed or {}).get("order", []) if isinstance(i, int) and 0 <= i < len(hits)]
        return [hits[i] for i in dict.fromkeys(order)] or hits


def _date(ts: Optional[str]) -> str:
    return (ts or "")[:10]


TYPE_LABEL = {"decision": "decisión", "conclusion": "conclusión", "fact": "hecho", "hypothesis": "hipótesis",
              "question": "pregunta", "unresolved": "pendiente", "commitment": "compromiso", "preference": "preferencia",
              "procedure": "procedimiento", "idea": "idea", "observation": "observación"}


def _format_hit(hit: Hit) -> str:
    where = f" [{hit.thread_title}]" if hit.thread_title else ""
    if hit.owner_type == "item":
        state = " (resuelto)" if hit.row["status"] == "closed" else ""
        return f"{_date(hit.when)} · {TYPE_LABEL.get(hit.row['type'], hit.row['type'])}{state} · {clip(hit.row['content'], 220)}{where}"
    return f"{_date(hit.when)} · episodio · {hit.row['title']}: {clip(hit.row.get('summary') or '', 200)}{where}"


def _format_status(status: dict) -> list:
    lines = [f"Thread «{status['title']}» [{status['status']}, última actividad {_date(status['last_active_at'])}]"]
    if status["summary"]:
        lines.append(f"  Resumen: {clip(status['summary'], 300)}")
    if status["decided"]:
        lines.append("  Decidido/concluido:")
        lines.extend(f"    • {clip(d['content'], 200)} ({_date(d['occurred_at'])})" for d in status["decided"][:5])
    if status["pending"]:
        lines.append("  Pendiente:")
        lines.extend(f"    • {clip(p['content'], 200)}" for p in status["pending"][:5])
    if status["last_episode"]:
        e = status["last_episode"]
        lines.append(f"  Último episodio ({_date(e['occurred_end'])}): {e['title']} — {clip(e.get('summary') or '', 200)}")
    return lines


def _public_item(r: dict) -> dict:
    return {"id": r["item_id"], "type": r["type"], "content": r["content"], "subject": r["subject"], "value": r["value"],
            "holder": r["holder"], "status": r["status"], "date": r["occurred_at"],
            "evidence_event_ids": json.loads(r["source_event_ids"])}


def _public_episode(e: dict) -> dict:
    return {"id": e["episode_id"], "title": e["title"], "summary": e["summary"], "start": e["occurred_start"],
            "end": e["occurred_end"], "evidence_event_ids": json.loads(e["source_event_ids"])}


def _public_status(s: dict) -> dict:
    return {"thread_id": s["thread_id"], "title": s["title"], "status": s["status"], "summary": s["summary"],
            "last_active_at": s["last_active_at"], "decided": [_public_item(d) for d in s["decided"]],
            "pending": [_public_item(p) for p in s["pending"]], "notes": [_public_item(n) for n in s["notes"]],
            "last_episode": _public_episode(s["last_episode"]) if s["last_episode"] else None}


def _public_hit(h: Hit) -> dict:
    base = _public_item(h.row) if h.owner_type == "item" else _public_episode(h.row)
    return {"kind": h.owner_type, "score": h.score, "thread": h.thread_title, **base}
