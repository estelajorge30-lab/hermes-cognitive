"""Comandos de memoria de ``hermes cog`` (F1.13): procesar, threads, episodios, búsqueda y contexto."""

from __future__ import annotations

import json

from . import jobs, paths, perception, threads, worker
from .retrieval import Retriever, classify
from .storage.db import connect, utc_now
from .textutil import clip


def setup(subs) -> None:
    proc = subs.add_parser("process", help="Procesa la cola cognitiva ahora (tramos con LLM, embeddings)")
    proc.add_argument("--backfill", action="store_true", help="Antes, anota turnos sin anotar y encola sus sesiones")
    proc.add_argument("--embed-all", action="store_true", help="Encola embeddings de todo lo que no tenga")
    proc.add_argument("--max", type=int, default=50, help="Máximo de trabajos")
    th = subs.add_parser("threads", help="Threads (líneas de trabajo) y su estado")
    th.add_argument("--status", default="all")
    th.add_argument("-n", type=int, default=20)
    ep = subs.add_parser("episodes", help="Episodios recientes")
    ep.add_argument("-n", type=int, default=15)
    ep.add_argument("--thread")
    show = subs.add_parser("show", help="Detalle de un thread, episodio o item, con su evidencia")
    show.add_argument("id")
    rec = subs.add_parser("recall", help="Lo que devolvería cog_recall")
    rec.add_argument("query", nargs="+")
    rec.add_argument("--as-of")
    rec.add_argument("--deep", action="store_true")
    ctx = subs.add_parser("context", help="Lo que el prefetch inyectaría antes de un turno con este mensaje")
    ctx.add_argument("query", nargs="+")
    rep = subs.add_parser("reprocess", help="Reprocesa una sesión (la segmentación anterior queda como superseded)")
    rep.add_argument("session_id")
    subs.add_parser("maintain", help="Mantenimiento de threads (DORMANT por inactividad)")
    bench = subs.add_parser("bench-llm", help="Calidad del procesador real sobre sesiones sintéticas (gasta llamadas)")
    bench.add_argument("--sessions", type=int, default=6)
    bench.add_argument("--seed", type=int, default=3)


def _open():
    from .store import open_for_home
    return open_for_home()


def _process(args) -> int:
    store = _open()
    try:
        if args.backfill:
            print("backfill:", perception.backfill(store.conn))
        if args.embed_all:
            owners = [list(r) for r in store.conn.execute(
                "SELECT 'thread', thread_id FROM threads UNION ALL SELECT 'episode', episode_id FROM episodes "
                "WHERE status != 'superseded' UNION ALL SELECT 'item', item_id FROM memory_items WHERE status != 'superseded'")]
            jobs.enqueue(store.conn, "embed", {"owners": owners})
            print(f"embeddings encolados para {len(owners)} objetos")
        results = worker.drain(store, str(paths.resolve_home()), max_jobs=args.max)
    finally:
        store.close()
    if not results:
        print("Cola vacía")
    for r in results:
        print(json.dumps(r, ensure_ascii=False))
    return 0 if all(r["ok"] or r.get("deferred") for r in results) else 2


def _threads(args) -> int:
    conn = connect(paths.db_path())
    try:
        rows = threads.list_threads(conn, status=args.status, limit=args.n)
        if not rows:
            print("Todavía no hay threads")
        for row in rows:
            pending = threads.open_items(conn, row["thread_id"])
            print(f"{row['thread_id']}  [{row['status']}]  {row['title']}")
            print(f"    {row['episode_count']} episodios · {(row['first_active_at'] or '')[:10]} → "
                  f"{(row['last_active_at'] or '')[:10]} · {len(pending)} pendientes")
            if row["summary"]:
                print(f"    {clip(row['summary'], 200)}")
    finally:
        conn.close()
    return 0


def _episodes(args) -> int:
    conn = connect(paths.db_path())
    try:
        sql = "SELECT e.* FROM episodes e"
        params: list = []
        if args.thread:
            sql += " JOIN episode_threads et ON et.episode_id = e.episode_id WHERE et.thread_id = ? AND"
            params.append(args.thread)
        else:
            sql += " WHERE"
        rows = conn.execute(sql + " e.status != 'superseded' ORDER BY e.occurred_start DESC LIMIT ?",
                            params + [args.n]).fetchall()
        for e in rows:
            th = conn.execute("SELECT t.title, et.role FROM episode_threads et JOIN threads t ON t.thread_id = et.thread_id "
                              "WHERE et.episode_id = ?", (e["episode_id"],)).fetchall()
            print(f"{e['episode_id']}  {e['occurred_start'][:16]}  [{e['status']}]  {e['title']}")
            print(f"    threads: {', '.join(t['title'] + ('*' if t['role'] == 'primary' else '') for t in th)}")
            if e["summary"]:
                print(f"    {clip(e['summary'], 240)}")
    finally:
        conn.close()
    return 0


def _show(args) -> int:
    conn = connect(paths.db_path())
    try:
        oid = args.id
        table = {"th": "threads", "ep": "episodes", "it": "memory_items", "en": "entities"}.get(oid[:2])
        key = {"threads": "thread_id", "episodes": "episode_id", "memory_items": "item_id", "entities": "entity_id"}.get(table)
        row = conn.execute(f"SELECT * FROM {table} WHERE {key} = ?", (oid,)).fetchone() if table else None
        if row is None:
            print(f"No encontré {oid}")
            return 1
        print(json.dumps(dict(row), ensure_ascii=False, indent=2))
        edges = conn.execute("SELECT relation, source_id, target_id FROM edges WHERE (source_id = ? OR target_id = ?) "
                             "AND valid_to IS NULL LIMIT 30", (oid, oid)).fetchall()
        if edges:
            print("Relaciones:")
            for e in edges:
                print(f"  {e['source_id']} —{e['relation']}→ {e['target_id']}")
        print("Evidencia en el ledger:")
        for event_id in json.loads(row["source_event_ids"])[:8]:
            ev = conn.execute("SELECT seq, ts, kind, payload FROM events WHERE event_id = ?", (event_id,)).fetchone()
            if ev:
                payload = json.loads(ev["payload"])
                print(f"  #{ev['seq']} {payload.get('occurred_at') or ev['ts']}  Jorge: {clip(str(payload.get('user') or ''), 160)}")
    finally:
        conn.close()
    return 0


def _recall(args) -> int:
    db = paths.db_path()
    conn = connect(db)
    try:
        query = " ".join(args.query)
        result = Retriever(conn, db_key=str(db), hermes_home=str(paths.resolve_home())).recall(
            query, as_of=args.as_of, deep=args.deep)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()
    return 0


def _context(args) -> int:
    db = paths.db_path()
    conn = connect(db)
    try:
        query = " ".join(args.query)
        text, count = Retriever(conn, db_key=str(db), hermes_home=str(paths.resolve_home())).context_block(query)
        print(f"intención: {classify(query)} · {count} recuerdos")
        print(text or "(no se inyectaría nada)")
    finally:
        conn.close()
    return 0


def _reprocess(args) -> int:
    store = _open()
    conn = store.conn
    try:
        conn.execute("BEGIN IMMEDIATE")
        episodes = [r["episode_id"] for r in conn.execute(
            "SELECT episode_id FROM episodes WHERE session_id = ? AND status != 'superseded'", (args.session_id,))]
        marks = ", ".join("?" for _ in episodes)
        if episodes:
            conn.execute(f"UPDATE episodes SET status = 'superseded', updated_at = ? WHERE episode_id IN ({marks})",
                         [utc_now(), *episodes])
            conn.execute(f"UPDATE memory_items SET status = 'superseded' WHERE episode_id IN ({marks})", episodes)
        conn.execute("UPDATE turn_annotations SET processed_at = NULL, processed_by = NULL WHERE session_id = ?",
                     (args.session_id,))
        perception.request_processing(conn, args.session_id, final=True)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        store.close()
    print(f"{len(episodes)} episodios marcados superseded; sesión en cola (`hermes cog process`)")
    return 0


def _maintain(_args) -> int:
    conn = connect(paths.db_path())
    try:
        print(f"{threads.maintain(conn)} threads pasaron a DORMANT")
    finally:
        conn.close()
    return 0


def _bench_llm(args) -> int:
    import sys
    from pathlib import Path
    bench_dir = Path(__file__).resolve().parents[2] / "bench"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    import llm_sample
    print(json.dumps(llm_sample.run(sessions=args.sessions, seed=args.seed), ensure_ascii=False, indent=2))
    return 0


HANDLERS = {"bench-llm": _bench_llm, "process": _process, "threads": _threads, "episodes": _episodes, "show": _show, "recall": _recall,
            "context": _context, "reprocess": _reprocess, "maintain": _maintain}
