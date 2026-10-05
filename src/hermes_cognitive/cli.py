"""``hermes cog``: inspección y mantenimiento de la entidad.

Corre bajo el perfil activo (``hermes -p cognitivo-dev cog status``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, cli_memory, embeddings, jobs, llm, paths
from .tasks import AUX_TASKS


def setup(parser: argparse.ArgumentParser) -> None:
    subs = parser.add_subparsers(dest="cog_command")
    subs.add_parser("status", help="Estado de la entidad, el ledger, los modelos y los embeddings")
    ledger = subs.add_parser("ledger", help="Ledger inmutable")
    ledger_subs = ledger.add_subparsers(dest="ledger_command")
    ledger_subs.add_parser("verify", help="Verifica la cadena de hashes completa")
    tail = ledger_subs.add_parser("tail", help="Últimos eventos")
    tail.add_argument("-n", type=int, default=10)
    tail.add_argument("--full", action="store_true", help="Muestra el payload completo")
    imp = subs.add_parser("import", help="Importa sesiones de un state.db de Hermes al ledger")
    imp.add_argument("--source", type=Path, help="state.db a importar (por defecto, el del perfil activo)")
    imp.add_argument("--dry-run", action="store_true")
    test = subs.add_parser("llm-test", help="Una llamada real por el selector de Hermes para verificar el ruteo")
    test.add_argument("--task", default="cognitive_processor", choices=[t.key for t in AUX_TASKS])
    subs.add_parser("embeddings", help="Verifica Ollama y el modelo de embeddings")
    cli_memory.setup(subs)


def dispatch(args: argparse.Namespace) -> int:
    handlers = {
        "status": _status,
        "ledger": _ledger,
        "import": _import,
        "llm-test": _llm_test,
        "embeddings": _embeddings,
        **cli_memory.HANDLERS,
    }
    handler = handlers.get(getattr(args, "cog_command", None))
    if handler is None:
        print("Uso: hermes cog {" + ",".join(handlers) + "}")
        return 1
    return handler(args) or 0


def _store():
    from .store import open_for_home
    return open_for_home()


def _aux_routing() -> list[tuple[str, str]]:
    """Lo configurado en el selector para cada tarea; ``auto`` = modelo principal."""
    try:
        from hermes_cli.config import load_config
        config = load_config()
    except Exception:
        config = {}
    main = (config.get("model") or {}) if isinstance(config, dict) else {}
    main_model = main.get("default") or main.get("model") or "?"
    aux = (config.get("auxiliary") or {}) if isinstance(config, dict) else {}
    rows = []
    for task in AUX_TASKS:
        cfg = aux.get(task.key) or {}
        provider, model = cfg.get("provider") or "auto", cfg.get("model") or ""
        shown = f"auto → modelo principal ({main_model})" if provider == "auto" and not model else f"{provider} / {model or 'default'}"
        effort = cfg.get("reasoning_effort") or task.defaults.get("reasoning_effort", "")
        rows.append((task.key, f"{shown}  [{task.phase}{', ' + effort if effort else ''}]"))
    return rows


def _status(_args) -> int:
    store = _store()
    agent = store.conn.execute("SELECT * FROM agents WHERE agent_id = ?", (store.agent_id,)).fetchone()
    kinds = store.conn.execute("SELECT kind, COUNT(*) AS n FROM events GROUP BY kind ORDER BY n DESC").fetchall()
    sessions = store.conn.execute("SELECT COUNT(DISTINCT session_id) FROM events WHERE session_id IS NOT NULL").fetchone()[0]
    print(f"Entidad cognitiva v{__version__}")
    print(f"  agent_id     {store.agent_id}")
    print(f"  lineage_id   {agent['lineage_id']}  (desde {agent['created_at']})")
    print(f"  almacén      {store.path}")
    print(f"  ledger       {store.ledger.count()} eventos, {sessions} sesiones")
    for row in kinds:
        print(f"    {row['kind']:<28}{row['n']}")
    memory = {name: store.conn.execute(sql).fetchone()[0] for name, sql in (
        ("threads", "SELECT COUNT(*) FROM threads WHERE status != 'MERGED'"),
        ("episodios", "SELECT COUNT(*) FROM episodes WHERE status != 'superseded'"),
        ("items", "SELECT COUNT(*) FROM memory_items WHERE status != 'superseded'"),
        ("pendientes abiertos", "SELECT COUNT(*) FROM memory_items WHERE status = 'open'"),
        ("entidades", "SELECT COUNT(*) FROM entities"),
        ("aristas", "SELECT COUNT(*) FROM edges WHERE valid_to IS NULL"),
        ("embeddings", "SELECT COUNT(*) FROM embeddings"),
        ("turnos sin procesar", "SELECT COUNT(*) FROM turn_annotations WHERE processed_at IS NULL"),
    )}
    print("Memoria  " + " · ".join(f"{v} {k}" for k, v in memory.items()))
    print("Costo    " + _cognition_cost(store.conn))
    queue_state = jobs.counts(store.conn)
    print("Cola     " + (" · ".join(f"{v} {k}" for k, v in sorted(queue_state.items())) or "vacía"))
    print("Modelos (selector de Hermes, `hermes model` → modelos auxiliares)")
    for key, shown in _aux_routing():
        print(f"  {key:<22}{shown}")
    print(f"  ctx.llm enlazado: {'sí' if llm.is_bound() else 'no (plugin cognitive-hooks no cargado)'}")
    emb = embeddings.status()
    state = "listo" if emb["model_installed"] else ("falta descargar el modelo" if emb["reachable"] else emb.get("error", "no disponible"))
    print(f"Embeddings     {emb['backend']} · {emb['model']} · {state}")
    store.close()
    return 0


def _cognition_cost(conn) -> str:
    """F1.14: llamadas del procesador por turno no trivial, y tokens gastados en pensar."""
    turns = conn.execute("SELECT COUNT(*) FROM turn_annotations WHERE salience != 'skip'").fetchone()[0]
    calls, tokens_in, tokens_out = 0, 0, 0
    for row in conn.execute("SELECT payload FROM events WHERE kind = 'processed'"):
        usage = json.loads(row["payload"]).get("usage") or {}
        calls += 1
        tokens_in += usage.get("input_tokens") or 0
        tokens_out += usage.get("output_tokens") or 0
    ratio = f"{calls / turns:.2f}" if turns else "—"
    return (f"{calls} llamadas del procesador para {turns} turnos no triviales ({ratio} por turno; "
            f"objetivo ≤ 1) · {tokens_in} tokens de entrada, {tokens_out} de salida")


def _ledger(args) -> int:
    store = _store()
    try:
        if args.ledger_command == "verify":
            result = store.ledger.verify()
            if result.ok:
                print(f"✓ Cadena íntegra: {result.events} eventos, {result.blobs_checked} blobs verificados")
                return 0
            print(f"✗ Ledger alterado en el evento {result.bad_seq}: {result.reason}")
            return 2
        if args.ledger_command == "tail":
            for row in store.ledger.tail(args.n):
                payload = json.loads(row["payload"])
                summary = payload if args.full else _summarize(payload)
                print(f"#{row['seq']} {row['ts']} {row['source']}/{row['kind']} "
                      f"session={row['session_id'] or '-'} model={row['model'] or '-'}")
                print("   " + json.dumps(summary, ensure_ascii=False, default=str)[: None if args.full else 300])
            return 0
        print("Uso: hermes cog ledger {verify,tail}")
        return 1
    finally:
        store.close()


def _summarize(payload: dict) -> dict:
    out = {}
    for key, value in payload.items():
        if key == "messages" and isinstance(value, list):
            out[key] = f"{len(value)} mensajes"
        elif isinstance(value, str) and len(value) > 120:
            out[key] = value[:120] + "…"
        else:
            out[key] = value
    return out


def _import(args) -> int:
    from .importer import import_state_db
    source = args.source or (paths.resolve_home() / "state.db")
    if not source.exists():
        print(f"No existe {source}")
        return 1
    store = _store()
    try:
        report = import_state_db(store, source, dry_run=args.dry_run)
        if not args.dry_run:
            from .perception import backfill
            queued = backfill(store.conn)
            print(f"Anotados {queued['annotated']} turnos; {queued['queued']} sesiones en cola "
                  "(`hermes cog process` para procesarlas ahora)")
    finally:
        store.close()
    verb = "Se importarían" if report.dry_run else "Importados"
    print(f"{verb}: {report.sessions_imported} sesiones, {report.turns} turnos, {report.messages} mensajes")
    print(f"  revisadas {report.sessions_seen} · ya capturadas en vivo {report.sessions_skipped_live}")
    for note in report.notes:
        print(f"  nota: {note}")
    return 0


def _llm_test(args) -> int:
    try:
        result = llm.complete_structured(
            args.task,
            instructions="Responde solo con JSON.",
            text='Devuelve {"ok": true, "eco": "entidad cognitiva"}',
            json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}, "eco": {"type": "string"}},
                         "required": ["ok", "eco"]},
            schema_name="cog_llm_test",
            purpose="cog llm-test",
        )
    except Exception as exc:
        print(f"✗ {exc.__class__.__name__}: {exc}")
        return 2
    print(f"✓ tarea {result.task} → Hermes resolvió {result.provider} / {result.model}")
    print(f"  respuesta: {result.parsed if result.parsed is not None else result.text!r}")
    print(f"  tokens: {result.usage}")
    return 0


def _embeddings(_args) -> int:
    report = embeddings.status()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["model_installed"]:
        return 1
    result = embeddings.embed(["el prototipo que probamos con Pedro en Huaraz"])
    print(f"✓ embedding de prueba: modelo {result['model']}, dimensión {result['dim']}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="cog")
    setup(parser)
    sys.exit(dispatch(parser.parse_args()))
