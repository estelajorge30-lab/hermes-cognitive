"""Consolidación (§13): la salida normalizada del procesador → memoria estructurada.

Una transacción por tramo: threads, episodios, items, entidades, aristas, pendientes cerrados,
índice léxico y cola de embeddings avanzan juntos o no avanzan. Cada fila lleva procedencia
(A5) apuntando a los eventos del ledger de los que sale.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from typing import Optional

from . import fts, graph, jobs, threads
from .ids import ulid
from .processor import OPEN_TYPES, ProcessorInput
from .provenance import insert_derived
from .storage.db import utc_now
from .textutil import clip, normalize


class StaleInput(RuntimeError):
    """Los turnos de este tramo ya los consolidó otro proceso."""


@dataclass
class ConsolidationReport:
    episodes_new: int = 0
    episodes_extended: int = 0
    threads_new: int = 0
    threads_reopened: int = 0
    items: int = 0
    items_closed: int = 0
    entities_new: int = 0
    edges: int = 0
    turns: int = 0
    to_embed: list = field(default_factory=list)
    thread_refs: dict = field(default_factory=dict)  # ref del procesador ("nuevo:x", "T1") -> thread_id


def apply(conn: sqlite3.Connection, agent_id: str, inp: ProcessorInput, out: dict, *, created_by: str,
          model: Optional[str] = None, provider: Optional[str] = None) -> ConsolidationReport:
    conn.execute("BEGIN IMMEDIATE")
    try:
        # Si otro proceso consolidó estos turnos mientras este pensaba, no se duplica la memoria.
        marks = ", ".join("?" for _ in inp.new_turns)
        done = conn.execute(f"SELECT COUNT(*) FROM turn_annotations WHERE processed_at IS NOT NULL AND event_id IN ({marks})",
                            [t.event_id for t in inp.new_turns]).fetchone()[0]
        if done:
            raise StaleInput(f"{done} de {len(inp.new_turns)} turnos ya fueron procesados por otro proceso")
        report = _apply(conn, agent_id, inp, out, created_by=created_by, model=model, provider=provider)
        if report.to_embed:
            jobs.enqueue(conn, "embed", {"owners": report.to_embed})
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return report


def _apply(conn, agent_id, inp: ProcessorInput, out: dict, *, created_by, model, provider) -> ConsolidationReport:
    report = ConsolidationReport()
    now = utc_now()
    prov = {"agent_id": agent_id, "created_by": created_by, "created_at": now, "model": model, "provider": provider}
    seq_event = inp.seq_to_event
    seq_time = {t.seq: t.occurred_at for t in inp.new_turns + inp.context_turns}
    all_new_events = [t.event_id for t in inp.new_turns]

    def events_for(seqs) -> list:
        return [seq_event[s] for s in seqs if s in seq_event] or all_new_events

    # 1. threads nuevos (antes que los episodios, que los referencian)
    ref_to_thread = dict(inp.thread_aliases)
    for nt in out["new_threads"]:
        segs = [s for s in out["segments"] if any(t["ref"] == nt["ref"] for t in s["threads"])]
        evidence = events_for([q for s in segs for q in s["turns"]])
        ref_to_thread[nt["ref"]] = _new_thread(conn, prov, nt["title"], nt["summary"], evidence, report)
    report.thread_refs = dict(ref_to_thread)

    # 2. episodios
    episode_ids, primary_thread = [], []
    for seg in out["segments"]:
        evidence = events_for(seg["turns"])
        start, end = seq_time[seg["turns"][0]], seq_time[seg["turns"][-1]]
        thread_ids = []
        for th in seg["threads"]:
            tid = ref_to_thread.get(th["ref"])
            if tid:
                tid = threads.resolve(conn, tid)
                if tid not in [t for t, _ in thread_ids]:
                    thread_ids.append((tid, th["role"]))
        if not thread_ids:
            thread_ids = [(_fallback_thread(conn, prov, seg, evidence, report), "primary")]

        if seg["episode"] == "E" and inp.open_episode:
            episode_id, new_episode = inp.open_episode["episode_id"], False
            old = conn.execute("SELECT summary, source_event_ids, start_seq FROM episodes WHERE episode_id = ?",
                               (episode_id,)).fetchone()
            merged_events = list(dict.fromkeys(json.loads(old["source_event_ids"]) + evidence))
            summary = clip(" ".join(filter(None, [old["summary"], seg["summary"]])), 1200)
            conn.execute(
                "UPDATE episodes SET end_seq = ?, occurred_end = ?, summary = ?, status = ?, source_event_ids = ?, "
                "updated_at = ? WHERE episode_id = ?",
                (seg["turns"][-1], end, summary, "closed" if seg["closes"] else "open", json.dumps(merged_events),
                 now, episode_id),
            )
            report.episodes_extended += 1
            title = conn.execute("SELECT title FROM episodes WHERE episode_id = ?", (episode_id,)).fetchone()["title"]
        else:
            conn.execute("UPDATE episodes SET status = 'closed', updated_at = ? WHERE session_id IS ? AND status = 'open'",
                         (now, inp.session_id))
            episode_id, new_episode, title, summary = "ep_" + ulid(), True, seg["title"], seg["summary"]
            insert_derived(conn, "episodes", {
                "episode_id": episode_id, "session_id": inp.session_id, "title": title, "summary": summary,
                "status": "closed" if seg["closes"] else "open", "start_seq": seg["turns"][0],
                "end_seq": seg["turns"][-1], "occurred_start": start, "occurred_end": end,
                "importance": seg["importance"], "confidence": seg["confidence"], "source_event_ids": evidence, **prov,
            })
            report.episodes_new += 1
        episode_ids.append(episode_id)
        primary_thread.append(next((t for t, r in thread_ids if r == "primary"), thread_ids[0][0]))
        for tid, role in thread_ids:
            conn.execute("INSERT OR IGNORE INTO episode_threads (episode_id, thread_id, role, created_at) VALUES (?, ?, ?, ?)",
                         (episode_id, tid, role, now))
            report.edges += bool(graph.add_edge(conn, prov, ("episode", episode_id), "PART_OF", ("thread", tid),
                                                evidence=evidence, valid_from=start))
            change = threads.touch(conn, tid, start=start, end=end, new_episode=new_episode, evidence=evidence,
                                   created_by=created_by)
            if change == "REOPENED":
                report.threads_reopened += 1
                graph.add_edge(conn, prov, ("thread", tid), "REOPENED_BY", ("episode", episode_id),
                               evidence=evidence, valid_from=start)
        fts.upsert(conn, "episode", episode_id, f"{title}. {summary}")
        report.to_embed.append(["episode", episode_id])

    # 3. items de memoria
    item_ids = []
    for item in out["items"]:
        seg_i = item["segment"]
        evidence = events_for(item["turns"]) if item["turns"] else events_for(out["segments"][seg_i]["turns"])
        when = seq_time[item["turns"][0]] if item["turns"] else seq_time[out["segments"][seg_i]["turns"][0]]
        item_id = "it_" + ulid()
        insert_derived(conn, "memory_items", {
            "item_id": item_id, "type": item["type"], "content": item["content"], "subject": item["subject"],
            "value": item["value"], "holder": item["holder"], "confidence": item["confidence"],
            "importance": item["importance"], "status": "open" if item["type"] in OPEN_TYPES else "current",
            "episode_id": episode_ids[seg_i], "thread_id": primary_thread[seg_i], "occurred_at": when,
            "source_event_ids": evidence, **prov,
        })
        relation = "DECIDED_IN" if item["type"] in ("decision", "conclusion") else "DERIVED_FROM"
        report.edges += bool(graph.add_edge(conn, prov, ("item", item_id), relation, ("episode", episode_ids[seg_i]),
                                            evidence=evidence, valid_from=when))
        fts.upsert(conn, "item", item_id, " ".join(filter(None, [item["subject"], item["content"], item["value"]])))
        report.to_embed.append(["item", item_id])
        item_ids.append(item_id)
        report.items += 1

    # 4. pendientes resueltos
    for closed in out["closed_items"]:
        event_id = seq_event.get(closed["turn"], all_new_events[-1])
        when = seq_time.get(closed["turn"], seq_time[inp.new_turns[-1].seq])
        updated = conn.execute(
            "UPDATE memory_items SET status = 'closed', closed_at = ?, closed_by_event = ? WHERE item_id = ? AND status = 'open'",
            (when, event_id, closed["item_id"]),
        ).rowcount
        if updated:
            report.items_closed += 1
            seg_i = next((i for i, s in enumerate(out["segments"]) if closed["turn"] in s["turns"]), len(episode_ids) - 1)
            graph.add_edge(conn, prov, ("episode", episode_ids[seg_i]), "RESOLVES", ("item", closed["item_id"]),
                           evidence=[event_id], valid_from=when)

    # 5. entidades
    entity_ids = {}
    for ent in out["entities"]:
        segs = ent["segments"]
        evidence = events_for([q for i in segs for q in out["segments"][i]["turns"]])
        when = seq_time[out["segments"][segs[0]]["turns"][0]]
        entity_id = _resolve_entity(conn, prov, ent, evidence, when, report)
        entity_ids[normalize(ent["name"])] = entity_id
        for i in segs:
            report.edges += bool(graph.add_edge(conn, prov, ("episode", episode_ids[i]), "MENTIONS",
                                                ("entity", entity_id), evidence=evidence, valid_from=when))

    # 6. relaciones propuestas por el procesador
    def node(ref: str) -> Optional[tuple]:
        ref = ref.strip()
        kind, _, rest = ref.partition(":")
        if kind == "item" and rest.isdigit() and int(rest) < len(item_ids):
            return ("item", item_ids[int(rest)])
        if kind == "episode" and rest.isdigit() and int(rest) < len(episode_ids):
            return ("episode", episode_ids[int(rest)])
        if kind == "entity" and rest:
            eid = entity_ids.get(normalize(rest)) or _find_entity(conn, rest)
            return ("entity", eid) if eid else None
        if ref in ref_to_thread:
            return ("thread", threads.resolve(conn, ref_to_thread[ref]))
        if ref in inp.item_aliases:
            return ("item", inp.item_aliases[ref])
        return None

    for link in out["links"]:
        source, target = node(link["source"]), node(link["target"])
        if source and target:
            report.edges += bool(graph.add_edge(conn, prov, source, link["relation"], target, evidence=all_new_events,
                                                valid_from=seq_time[inp.new_turns[0].seq], confidence=link["confidence"]))

    # 7. cambios de estado y resúmenes de threads
    for up in out["thread_updates"]:
        tid = ref_to_thread.get(up["ref"])
        if not tid:
            continue
        if up["summary"]:
            conn.execute("UPDATE threads SET summary = ?, updated_at = ? WHERE thread_id = ?", (up["summary"], now, tid))
            row = conn.execute("SELECT title, summary FROM threads WHERE thread_id = ?", (tid,)).fetchone()
            fts.upsert(conn, "thread", tid, f"{row['title']}. {row['summary'] or ''}")
            report.to_embed.append(["thread", tid])
        if up["status"] == "MERGED" and up["merge_into"] and ref_to_thread.get(up["merge_into"]) not in (None, tid):
            target = threads.resolve(conn, ref_to_thread[up["merge_into"]])
            threads.set_status(conn, tid, "MERGED", reason="fusionado por el procesador", at=now,
                               evidence=all_new_events, created_by=created_by, merged_into=target)
            conn.execute("UPDATE episode_threads SET thread_id = ? WHERE thread_id = ? AND episode_id NOT IN "
                         "(SELECT episode_id FROM episode_threads WHERE thread_id = ?)", (target, tid, target))
            conn.execute("UPDATE memory_items SET thread_id = ? WHERE thread_id = ?", (target, tid))
        elif up["status"] in ("PARKED", "RESOLVED", "ACTIVE"):
            threads.set_status(conn, tid, up["status"], reason="indicado por el procesador",
                               at=seq_time[inp.new_turns[-1].seq], evidence=all_new_events, created_by=created_by)

    # 8. turnos procesados
    for t in inp.new_turns:
        conn.execute("UPDATE turn_annotations SET processed_at = ?, processed_by = ? WHERE event_id = ?",
                     (now, created_by, t.event_id))
    report.turns = len(inp.new_turns)
    return report


def _new_thread(conn, prov, title: str, summary: str, evidence: list, report: ConsolidationReport) -> str:
    thread_id = "th_" + ulid()
    insert_derived(conn, "threads", {"thread_id": thread_id, "title": title, "summary": summary or None,
                                     "status": "ACTIVE", "source_event_ids": evidence, **prov})
    conn.execute("INSERT INTO thread_status_history (thread_id, from_status, to_status, reason, at, source_event_ids, "
                 "created_by) VALUES (?, NULL, 'ACTIVE', 'creado', ?, ?, ?)",
                 (thread_id, prov["created_at"], json.dumps(evidence), prov["created_by"]))
    fts.upsert(conn, "thread", thread_id, f"{title}. {summary or ''}")
    report.to_embed.append(["thread", thread_id])
    report.threads_new += 1
    return thread_id


def _fallback_thread(conn, prov, seg: dict, evidence: list, report: ConsolidationReport) -> str:
    """Segmento sin thread: el más parecido por texto, o uno nuevo con el título del episodio."""
    hits = fts.search(conn, f"{seg['title']} {seg['summary']}", limit=3, owner_types=("thread",))
    for _, thread_id, score in hits:
        row = conn.execute("SELECT status FROM threads WHERE thread_id = ?", (thread_id,)).fetchone()
        if row and row["status"] not in ("MERGED", "ARCHIVED") and score >= 3.0:
            return threads.resolve(conn, thread_id)
    return _new_thread(conn, prov, seg["title"], seg["summary"], evidence, report)


def _find_entity(conn, name: str) -> Optional[str]:
    norm = normalize(name)
    row = conn.execute("SELECT entity_id FROM entities WHERE norm_name = ? ORDER BY mention_count DESC LIMIT 1",
                       (norm,)).fetchone()
    if row:
        return row["entity_id"]
    for cand in conn.execute("SELECT entity_id, aliases FROM entities WHERE aliases LIKE ?", (f"%{name}%",)):
        if norm in {normalize(a) for a in json.loads(cand["aliases"] or "[]")}:
            return cand["entity_id"]
    return None


def _resolve_entity(conn, prov, ent: dict, evidence: list, when: str, report: ConsolidationReport) -> str:
    entity_id = _find_entity(conn, ent["name"]) or next(filter(None, (_find_entity(conn, a) for a in ent["aliases"])), None)
    if entity_id:
        row = conn.execute("SELECT aliases, last_seen_at FROM entities WHERE entity_id = ?", (entity_id,)).fetchone()
        aliases = list(dict.fromkeys(json.loads(row["aliases"] or "[]") + ent["aliases"]))
        conn.execute("UPDATE entities SET mention_count = mention_count + 1, last_seen_at = ?, aliases = ? WHERE entity_id = ?",
                     (max(row["last_seen_at"], when), json.dumps(aliases, ensure_ascii=False), entity_id))
        return entity_id
    entity_id = "en_" + ulid()
    insert_derived(conn, "entities", {
        "entity_id": entity_id, "name": ent["name"], "norm_name": normalize(ent["name"]), "kind": ent["kind"],
        "aliases": json.dumps(ent["aliases"], ensure_ascii=False), "first_seen_at": when, "last_seen_at": when,
        "source_event_ids": evidence, **prov,
    })
    fts.upsert(conn, "entity", entity_id, " ".join([ent["name"], *ent["aliases"]]))
    report.entities_new += 1
    return entity_id
