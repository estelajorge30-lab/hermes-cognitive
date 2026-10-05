"""Extractor oráculo y sistema de respuesta para el benchmark (F1.14).

Correr el LLM sobre 18.000 turnos sintéticos sería caro, así que se separan dos preguntas:

1. ¿El resto del sistema funciona? — ``OracleProcessor`` arma, a partir de las etiquetas del
   generador, la salida que daría un procesador *perfecto* y la pasa por la consolidación real
   (threads, episodios, items, grafo, tiempo). Si aquí fallan las respuestas, el problema no es
   el LLM.
2. ¿Qué tan bien extrae el LLM? — se mide aparte con una muestra pequeña (``--llm-sample``).

``MemorySystem`` responde las preguntas usando la recuperación real (``Retriever``): encuentra el
thread o los items por el texto de la pregunta, como lo haría la entidad.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from typing import Any, Optional

from hermes_cognitive import consolidation, processor, threads
from hermes_cognitive.retrieval import Retriever


class OracleProcessor:
    def __init__(self, conn: sqlite3.Connection, agent_id: str, truth: dict):
        self.conn = conn
        self.agent_id = agent_id
        self.thread_title = {t["id"]: t["title"] for t in truth["threads"]}
        self.thread_map: dict = {}        # TH id del generador -> thread_id
        self.loop_items: dict = {}        # (TH, loop) -> item_id
        self.turn_items: dict = {}        # bench turn id -> item_id
        self.seq_turn: dict = {}          # seq -> turno del generador

    def process_session(self, session_id: str) -> int:
        batches = 0
        first = self.conn.execute("SELECT MIN(occurred_at) FROM turn_annotations WHERE session_id = ?",
                                  (session_id,)).fetchone()[0]
        if first:
            threads.maintain(self.conn, now=first)  # el reloj es el de la vida simulada, no el real
        while True:
            inp = processor.build_input(self.conn, session_id, final=True)
            if inp is None:
                return batches
            out = self._output(inp)
            report = consolidation.apply(self.conn, self.agent_id, inp, out, created_by="oracle:v1",
                                         model="oracle", provider="bench")
            for ref, thread_id in report.thread_refs.items():
                if ref.startswith("nuevo:"):
                    self.thread_map.setdefault(ref.split(":", 1)[1], thread_id)
            self._remember_items(inp)
            batches += 1

    def _thread_ref(self, inp, gen_id: str, title: str, new_threads: list) -> str:
        if gen_id in self.thread_map:
            alias = f"G:{gen_id}"
            inp.thread_aliases[alias] = self.thread_map[gen_id]
            return alias
        ref = f"nuevo:{gen_id}"
        if all(t["ref"] != ref for t in new_threads):
            new_threads.append({"ref": ref, "title": title, "summary": ""})
        return ref

    def _output(self, inp) -> dict:
        segments, items, closed, entities, links, new_threads = [], [], [], [], [], []
        current_key = None
        for t in inp.new_turns:
            turn = self.seq_turn[t.seq]
            tags = turn["tags"]
            if "thread" in tags:
                key, gen_thread, title = tags["episode"], tags["thread"], self.thread_title[tags["thread"]]
            elif "preference" in tags:
                key, gen_thread, title = f"pref:{t.seq}", "PREFS", "Preferencias personales"
            else:
                key, gen_thread, title = f"people:{t.seq}", "PEOPLE", "Personas y relaciones"
            if key != current_key:
                ref = self._thread_ref(inp, gen_thread, title, new_threads)
                segments.append({"episode": "nuevo", "title": tags.get("concept") or title, "summary": turn["user"],
                                 "turns": [], "closes": True, "threads": [{"ref": ref, "role": "primary"}],
                                 "importance": 0.5, "confidence": 1.0, "_gen_thread": gen_thread})
                current_key = key
            seg = segments[-1]
            seg["turns"].append(t.seq)
            index = len(segments) - 1

            def item(kind, subject, value, holder="user"):
                items.append({"type": kind, "content": turn["user"], "subject": subject, "value": value,
                              "holder": holder, "turns": [t.seq], "segment": index, "confidence": 1.0,
                              "importance": 0.6, "_bench_turn": turn["turn_id"]})

            if "decision" in tags:
                item("decision", tags["concept"], tags["decision"])
                if "contradicts" in tags:
                    pass  # F2: reconsolidación; en F1 se guarda la decisión nueva y la vieja sigue vigente
            if "depends_on" in tags and tags["depends_on"] in self.turn_items:
                alias = f"G{len(inp.item_aliases) + 1}"
                inp.item_aliases[alias] = self.turn_items[tags["depends_on"]]
                prev_decision = next((i for i in range(len(items) - 1, -1, -1) if items[i]["type"] == "decision"), None)
                if prev_decision is not None:
                    links.append({"source": f"item:{prev_decision}", "relation": "DEPENDS_ON", "target": alias,
                                  "confidence": 1.0})
            if "open_loop" in tags:
                item("unresolved", tags["concept"], tags["open_loop"])
            if "closes_loop" in tags:
                key_loop = (tags["thread"], tags["closes_loop"])
                if key_loop in self.loop_items:
                    alias = f"G{len(inp.item_aliases) + 1}"
                    inp.item_aliases[alias] = self.loop_items[key_loop]
                    closed.append({"item_id": self.loop_items.pop(key_loop), "turn": t.seq, "reason": "oráculo"})
            if tags.get("false_memory"):
                item("fact", f"revisión de {tags['concept']}", turn["user"].rsplit(" ", 1)[-1].rstrip("."))
            if "corrects" in tags:
                item("fact", f"revisión de {tags['concept']}", turn["user"].rsplit(" ", 1)[-1].rstrip("."))
            if "preference" in tags:
                item("preference", tags["preference"], tags["value"])
            if "commitment" in tags:
                item("commitment", tags["person"], tags["commitment"])
            if "person" in tags:
                entities.append({"name": tags["person"], "kind": "person", "aliases": [], "segments": [index]})
            if "concept" in tags:
                entities.append({"name": tags["concept"], "kind": "concept", "aliases": [], "segments": [index]})
        for seg in segments:
            seg.pop("_gen_thread")
        self._pending_items = [(i.pop("_bench_turn"), i) for i in items]
        return {"segments": segments, "new_threads": new_threads, "thread_updates": [], "items": items,
                "closed_items": closed, "entities": entities, "links": links,
                "boundary": {"p_end_session": 1.0, "p_end_episode": 1.0}}

    def _remember_items(self, inp) -> None:
        seq_event = inp.seq_to_event
        for bench_turn, item in self._pending_items:
            event_id = seq_event[item["turns"][0]]
            row = self.conn.execute(
                "SELECT item_id, thread_id FROM memory_items WHERE source_event_ids LIKE ? AND type = ? AND "
                "COALESCE(value, '') = COALESCE(?, '') ORDER BY created_at DESC LIMIT 1",
                (f'%"{event_id}"%', item["type"], item["value"])).fetchone()
            if not row:
                continue
            self.turn_items[bench_turn] = row["item_id"]
            if item["type"] == "unresolved":
                gen_thread = next((g for g, tid in self.thread_map.items() if tid == row["thread_id"]), None)
                self.loop_items[(gen_thread, item["value"])] = row["item_id"]


class MemorySystem:
    """Responde con la memoria real. Para encontrar *de qué* habla la pregunta usa la recuperación."""

    name = "memoria F1 (extracción oráculo + recuperación real)"

    def __init__(self, conn: sqlite3.Connection, retriever: Retriever, event_turn: dict, truth: dict,
                 thread_map: dict):
        self.conn = conn
        self.r = retriever
        self.event_turn = event_turn  # event_id -> bench turn id
        self.turn_event = {t: e for e, t in event_turn.items()}
        self.thread_map = thread_map  # TH del generador -> thread_id
        self.turn_episode = {tid: e["episode_id"] for t in truth["threads"] for e in t["episodes"] for tid in e["turn_ids"]}
        self.thread_title_by_gen = {t["id"]: t["title"] for t in truth["threads"]}
        self.thread_hits = 0
        self.thread_total = 0

    def _thread(self, q: dict, as_of: str) -> Optional[str]:
        matches = self.r.match_threads(q["question"], as_of=as_of, k=1)
        if not matches:
            return None
        thread = matches[0][0]
        if "thread" in q:
            self.thread_total += 1
            self.thread_hits += thread["thread_id"] == self.thread_map.get(q["thread"])
        return thread["thread_id"]

    def _turns_of(self, row) -> list:
        return [self.event_turn[e] for e in json.loads(row["source_event_ids"]) if e in self.event_turn]

    def _subject(self, q: dict, as_of: str, kind: str, prefix: str = "") -> Optional[str]:
        votes: dict = defaultdict(float)
        for hit in self.r.search(q["question"], as_of=as_of, k=15, owner_types=("item",)):
            if hit.row["type"] == kind and (hit.row["subject"] or "").startswith(prefix):
                votes[hit.row["subject"]] += hit.score
        return max(votes, key=votes.get) if votes else None

    def answer(self, q: dict, as_of: str) -> Optional[Any]:
        kind = q["type"]
        if kind in ("concluded", "pending", "origin", "contradiction"):
            thread_id = self._thread(q, as_of)
            if not thread_id:
                return None
            if kind == "concluded":
                decided = [d for d in self.r.thread_status(thread_id, as_of=as_of, limit=50)["decided"] if d["type"] == "decision"]
                return decided[0]["value"] if decided else None
            if kind == "pending":
                return [p["value"] for p in self.r.thread_status(thread_id, as_of=as_of, limit=500)["pending"]]
            if kind == "origin":
                first = self.r.history(thread_id, as_of=as_of, limit=1)
                turns = self._turns_of(first[0]) if first else []
                return self.turn_episode.get(turns[0]) if turns else None
            decisions = self.conn.execute("SELECT * FROM memory_items WHERE thread_id = ? AND type = 'decision' "
                                          "AND occurred_at <= ? ORDER BY occurred_at", (thread_id, as_of)).fetchall()
            changes = [b for a, b in zip(decisions, decisions[1:]) if a["value"] != b["value"]]
            return self._turns_of(changes[-1])[0] if changes else None
        if kind in ("opinion_change", "time_travel"):
            subject = self._subject(q, as_of, "preference") or _key_from(q["question"])
            rows = self.conn.execute("SELECT value FROM memory_items WHERE type = 'preference' AND subject = ? "
                                     "AND occurred_at <= ? ORDER BY occurred_at", (subject, as_of)).fetchall()
            values = [r["value"] for r in rows]
            values = [v for i, v in enumerate(values) if i == 0 or v != values[i - 1]]
            return values if kind == "opinion_change" else (values[-1] if values else None)
        if kind == "false_memory":
            subject = self._subject(q, as_of, "fact", "revisión de")
            row = self.conn.execute("SELECT value FROM memory_items WHERE type = 'fact' AND subject = ? AND occurred_at <= ? "
                                    "ORDER BY occurred_at DESC LIMIT 1", (subject, as_of)).fetchone()
            return row["value"] if row else None
        if kind == "dependents":
            item_id = self.conn.execute("SELECT item_id FROM memory_items WHERE source_event_ids LIKE ? AND type = 'decision'",
                                        (f'%"{self.turn_event.get(q["about_turn"], "-")}"%',)).fetchone()
            if not item_id:
                return []
            rows = self.conn.execute("SELECT m.* FROM edges e JOIN memory_items m ON m.item_id = e.source_id "
                                     "WHERE e.relation = 'DEPENDS_ON' AND e.target_id = ?", (item_id["item_id"],)).fetchall()
            return [t for r in rows for t in self._turns_of(r)]
        return None  # prospective: F2


def _key_from(question: str) -> str:
    for prefix in ("preferencia de ", "Qué "):
        if prefix in question:
            return question.split(prefix, 1)[1].split(" prefería")[0].rstrip("?")
    return ""
