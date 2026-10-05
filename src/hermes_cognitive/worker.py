"""Ejecuta la cola cognitiva: procesar tramos (LLM), embeber (Ollama) y mantener threads.

Corre en un hilo del provider durante las sesiones, y también desde ``hermes cog process`` (o un
cron) para drenar lo que quedó pendiente. Si falta un recurso (``ctx.llm`` no cargado, Ollama
apagado) el trabajo vuelve a la cola sin gastar intentos.

Cada tramo procesado deja un evento ``cognition/processed`` en el ledger: también las acciones de
la propia entidad son experiencia (§19), y así queda medido cuánto cuesta pensar (F1.14).
"""

from __future__ import annotations

import logging
import urllib.error
from dataclasses import asdict
from typing import Optional

from . import __version__, consolidation, jobs, llm, processor, threads, vectors
from .store import Store
from .storage.db import utc_now

logger = logging.getLogger(__name__)

MAX_BATCHES_PER_JOB = 10
CREATED_BY = f"llm:cognitive_processor@{__version__}"


class ResourceUnavailable(RuntimeError):
    pass


def process_session(store: Store, session_id: Optional[str], *, final: bool) -> dict:
    conn = store.conn
    totals = {"batches": 0, "llm_calls": 0, "turns": 0, "episodes_new": 0, "items": 0, "threads_new": 0}
    for _ in range(MAX_BATCHES_PER_JOB):
        inp = processor.build_input(conn, session_id, final=final)
        if inp is None:
            break
        if all(t.salience == "skip" for t in inp.new_turns) and not inp.open_episode:
            now = utc_now()
            for t in inp.new_turns:
                conn.execute("UPDATE turn_annotations SET processed_at = ?, processed_by = 'salience:skip' "
                             "WHERE event_id = ?", (now, t.event_id))
            totals["turns"] += len(inp.new_turns)
            continue
        if not llm.is_bound():
            raise ResourceUnavailable("ctx.llm no disponible en este proceso")
        out, result = processor.process(inp)
        try:
            report = consolidation.apply(conn, store.agent_id, inp, out, created_by=CREATED_BY,
                                         model=result.model, provider=result.provider)
        except consolidation.StaleInput as exc:
            logger.info("cognitive: %s; se descarta este resultado", exc)
            totals["llm_calls"] += 1
            continue
        summary = {k: v for k, v in asdict(report).items() if k != "to_embed"}
        store.ledger.append("cognition", "processed", {
            "task": result.task, "turns": [t.seq for t in inp.new_turns], "report": summary,
            "usage": result.usage, "final": inp.final,
        }, session_id=session_id, model=result.model, provider=result.provider)
        totals["batches"] += 1
        totals["llm_calls"] += 1
        for key in ("turns", "episodes_new", "items", "threads_new"):
            totals[key] += summary[key]
    threads.maintain(conn)
    return totals


def run_job(store: Store, job: dict, hermes_home: Optional[str]) -> dict:
    kind, payload = job["kind"], job["payload"]
    if kind == "process_session":
        return process_session(store, payload.get("session_id"), final=bool(payload.get("final")))
    if kind == "embed":
        try:
            return {"embedded": vectors.embed_owners(store.conn, payload["owners"], hermes_home)}
        except (urllib.error.URLError, OSError) as exc:
            raise ResourceUnavailable(f"Ollama no responde: {exc}") from exc
    if kind == "maintain":
        return {"dormant": threads.maintain(store.conn, now=payload.get("now"))}
    raise ValueError(f"tipo de trabajo desconocido: {kind}")


def drain(store: Store, hermes_home: Optional[str], *, max_jobs: int = 50, kinds: Optional[tuple] = None,
          should_stop=lambda: False) -> list[dict]:
    results, blocked = [], set()
    for _ in range(max_jobs):
        if should_stop():
            break
        wanted = tuple(k for k in (kinds or ("process_session", "embed", "maintain")) if k not in blocked)
        if not wanted:
            break
        job = jobs.claim(store.conn, wanted)
        if job is None:
            break
        try:
            with jobs.Heartbeat(str(store.path), job["id"]):
                outcome = run_job(store, job, hermes_home)
            jobs.complete(store.conn, job["id"])
            results.append({"job": job["id"], "kind": job["kind"], "ok": True, **outcome})
        except ResourceUnavailable as exc:
            jobs.release(store.conn, job["id"])
            blocked.add(job["kind"])
            results.append({"job": job["id"], "kind": job["kind"], "ok": False, "deferred": str(exc)})
        except Exception as exc:
            logger.exception("cognitive: falló el trabajo %s (%s)", job["id"], job["kind"])
            jobs.fail(store.conn, job["id"], f"{exc.__class__.__name__}: {exc}")
            results.append({"job": job["id"], "kind": job["kind"], "ok": False, "error": str(exc)})
    return results
