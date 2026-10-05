"""``CognitiveProvider``: el enchufe con Hermes (``memory.provider: cognitive``).

F0: captura cada turno y cada evento de sesión en el ledger, espejo de USER.md/MEMORY.md y
resultados de subagentes.
F1: anota cada turno (salience + fronteras), procesa tramos en segundo plano (episodios, threads,
memoria, grafo, embeddings), inyecta recuerdos antes de cada turno (``prefetch``) y expone
``cog_recall`` y ``cog_threads``.

Contrato de Hermes respetado:
- ``sync_turn`` no bloquea: las escrituras van a un hilo propio y el trabajo cognitivo a otro,
  ambos creados con ``spawn_context_thread`` (conservan el scope del perfil)
- Solo escribe en contexto ``primary``; subagentes, cron y flush no escriben
- Lo recuperado viaja en el mensaje de usuario (``prefetch``), nunca en el system prompt
- Toda ruta sale del ``hermes_home`` recibido en ``initialize``
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from agent.memory_provider import MemoryProvider, RecallStatus, spawn_context_thread

from . import embeddings, paths, perception, runtime, tools, worker
from .capture import turn_payload
from .retrieval import Retriever
from .storage.db import connect
from .store import Store, open_for_home

logger = logging.getLogger(__name__)

_STOP = object()
WRITE_CONTEXTS = {"primary"}
# Un `hermes -z` termina en segundos: no conviene empezar una llamada LLM por trabajo viejo que
# moriría con el proceso. Lo pendiente de sesiones anteriores espera a que la sesión dure un poco.
BACKLOG_DELAY_S = 20.0
DEBOUNCE_S = 2.0
IDLE_POLL_S = 60.0
PREFETCH_MAX_CHARS = 1800


class _Writer:
    """Un hilo, una conexión: todas las escrituras del ledger pasan por aquí en orden."""

    def __init__(self, hermes_home: str, on_job: Callable[[], None]):
        self._home = hermes_home
        self._on_job = on_job
        self._queue: "queue.Queue[Any]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._store: Optional[Store] = None

    def start(self) -> None:
        self._thread = spawn_context_thread(self._run, name="cognitive-ledger-writer")
        self._thread.start()

    def submit(self, job: Callable[[Store], Any]) -> None:
        self._queue.put(job)

    def flush(self, timeout: float = 10.0) -> bool:
        done = threading.Event()
        self._queue.put(lambda _store: done.set())
        return done.wait(timeout)

    def stop(self, timeout: float = 10.0) -> None:
        if self._thread is None:
            return
        self._queue.put(_STOP)
        self._thread.join(timeout)

    def _run(self) -> None:
        try:
            self._store = open_for_home(self._home)
        except Exception:
            logger.exception("cognitive: no se pudo abrir el almacén en %s", self._home)
            return
        while True:
            job = self._queue.get()
            if job is _STOP:
                break
            try:
                if job(self._store) == "job":
                    self._on_job()
            except Exception:
                logger.exception("cognitive: falló una escritura en el ledger")
        self._store.close()


class _Cognition:
    """Hilo de fondo que drena la cola cognitiva (procesar tramos, embeber)."""

    def __init__(self, hermes_home: str):
        self._home = hermes_home
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._started_at = time.monotonic()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = spawn_context_thread(self._run, name="cognitive-worker")
        self._thread.start()

    def notify(self) -> None:
        self._wake.set()

    def stop(self, timeout: float = 1.0) -> None:
        self._stop.set()
        self._wake.set()
        # Espera breve: si hay una llamada LLM en curso, el hilo (daemon) no retiene el cierre y el
        # lease del trabajo vence solo para que otro proceso lo retome.
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self) -> None:
        store: Optional[Store] = None
        backlog_done = False
        while not self._stop.is_set():
            woke = self._wake.wait(IDLE_POLL_S if backlog_done else BACKLOG_DELAY_S)
            if self._stop.is_set():
                break
            if woke:
                self._wake.clear()
                if self._stop.wait(DEBOUNCE_S):  # deja que lleguen los turnos de una ráfaga
                    break
            elif not backlog_done and time.monotonic() - self._started_at < BACKLOG_DELAY_S:
                continue
            backlog_done = True
            try:
                store = store or open_for_home(self._home)
                worker.drain(store, self._home, should_stop=self._stop.is_set)
            except Exception:
                logger.exception("cognitive: falló el trabajo de fondo")
        if store is not None:
            store.close()


class CognitiveProvider(MemoryProvider):

    def __init__(self) -> None:
        self._home: Optional[str] = None
        self._writer: Optional[_Writer] = None
        self._cognition: Optional[_Cognition] = None
        self._session_id = ""
        self._turn_lock = threading.Lock()
        self._turns: Dict[str, Dict[str, Any]] = {}
        self._last_turn: Dict[str, Any] = {}
        self._recall: Optional[RecallStatus] = None

    @property
    def name(self) -> str:
        return "cognitive"

    def is_available(self) -> bool:
        return True  # solo SQLite (+ Ollama y ctx.llm opcionales); nada que configurar para capturar

    def initialize(self, session_id: str, **kwargs) -> None:
        self._home = str(paths.resolve_home(kwargs.get("hermes_home")))
        self._session_id = session_id or ""
        open_for_home(self._home).close()  # esquema migrado antes del primer prefetch
        if kwargs.get("agent_context", "primary") not in WRITE_CONTEXTS:
            return
        self._cognition = _Cognition(self._home)
        self._writer = _Writer(self._home, on_job=self._cognition.notify)
        self._writer.start()
        self._cognition.start()
        meta = {key: kwargs.get(key) for key in (
            "platform", "agent_identity", "agent_context", "parent_session_id", "user_id", "user_name",
            "chat_id", "gateway_session_key", "session_title", "cwd",
        ) if kwargs.get(key) not in (None, "")}
        self._record("session", "session_start", meta)

    # -- recuperación ----------------------------------------------------------

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        self._recall = None
        if not self._home:
            return ""
        db = paths.db_path(self._home)
        conn = connect(db)
        try:
            text, count = Retriever(conn, db_key=str(db), hermes_home=self._home).context_block(
                query, session_id=session_id or self._session_id, max_chars=PREFETCH_MAX_CHARS)
        finally:
            conn.close()
        if count:
            self._recall = RecallStatus(provider_label="Memoria cognitiva", count=count)
        return text

    def recall_status(self) -> Optional[RecallStatus]:
        return self._recall

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return tools.SCHEMAS

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        if tool_name not in tools.NAMES:
            return json.dumps({"error": f"herramienta desconocida: {tool_name}"})
        try:
            return tools.handle(tool_name, args or {}, hermes_home=self._home)
        except Exception as exc:
            logger.exception("cognitive: falló %s", tool_name)
            return json.dumps({"error": f"{exc.__class__.__name__}: {exc}"})

    # -- captura -----------------------------------------------------------------

    def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
        # Hermes llama sync_turn en su propio hilo de fondo, así que el turno N+1 puede empezar
        # antes de que se sincronice el N: los metadatos se guardan por mensaje, no en una variable.
        meta = {
            "turn_index": turn_number,
            "model": kwargs.get("model"),
            "platform": kwargs.get("platform"),
            "author": _author(kwargs.get("author_id"), kwargs.get("author_name"), kwargs.get("author_is_bot")),
        }
        with self._turn_lock:
            self._turns[str(message)] = meta
            self._last_turn = meta
            while len(self._turns) > 32:
                self._turns.pop(next(iter(self._turns)))

    def _turn_meta(self, user_content: str) -> Dict[str, Any]:
        with self._turn_lock:
            meta = self._turns.pop(str(user_content), None)
            if meta is None:
                # sync_turn recibe el mensaje sin el andamiaje de skills; el más reciente es el candidato.
                meta = dict(self._last_turn)
        return dict(meta)

    def sync_turn(
        self, user_content: str, assistant_content: str, *, session_id: str = "",
        messages: Optional[List[Dict[str, Any]]] = None, turn_author: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._writer is None:
            return
        turn = self._turn_meta(user_content)
        author = turn.pop("author", None) or (turn_author or None)
        session = session_id or self._session_id
        api = runtime.take_turn(session)
        model = api.get("response_model") or api.get("model") or turn.pop("model", None)
        turn.pop("model", None)
        turn_index = turn.pop("turn_index", None)
        if api:
            turn["api"] = {"calls": api.get("api_calls"), "requested_model": api.get("model"),
                           "usage": api.get("usage") or {}}
        payload = turn_payload(user_content, assistant_content, messages, turn)

        def write(store: Store) -> Optional[str]:
            row = store.ledger.append("turn", "turn", payload, session_id=session, turn_index=turn_index,
                                      author=author, model=model, provider=api.get("provider"))
            event = store.conn.execute("SELECT * FROM events WHERE seq = ?", (row["seq"],)).fetchone()
            return "job" if perception.on_turn_event(store.conn, event) else None

        self._writer.submit(write)

    def on_memory_write(self, action: str, target: str, content: str,
                        metadata: Optional[Dict[str, Any]] = None) -> None:
        self._record("memory_write", f"builtin_{target}_{action}",
                     {"action": action, "target": target, "content": content, "metadata": metadata or {}})

    def on_delegation(self, task: str, result: str, *, child_session_id: str = "", **kwargs) -> None:
        self._record("delegation", "delegation_result",
                     {"task": task, "result": result, "child_session_id": child_session_id})

    def on_session_switch(self, new_session_id: str, *, parent_session_id: str = "", reset: bool = False,
                          rewound: bool = False, **kwargs) -> None:
        old = self._session_id
        self._session_id = new_session_id or old
        self._record("session", "session_switch",
                     {"from": old, "to": new_session_id, "parent_session_id": parent_session_id,
                      "reset": reset, "rewound": rewound})
        if old and old != new_session_id:
            self._request_processing(old, final=True)

    def on_pre_compress(self, messages: List[Dict[str, Any]]) -> str:
        # Registro, no extracción: el original sigue en el ledger aunque Hermes comprima el contexto.
        self._record("session", "context_compression", {"messages_before": len(messages or [])})
        return ""

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        self._record("session", "session_end", {"messages": len(messages or [])})
        self._request_processing(self._session_id, final=True)
        if self._writer is not None:
            self._writer.flush(timeout=5.0)

    def shutdown(self) -> None:
        if self._cognition is not None:
            self._cognition.stop()
            self._cognition = None
        if self._writer is not None:
            self._writer.stop()
            self._writer = None

    def _request_processing(self, session_id: str, *, final: bool) -> None:
        if self._writer is None or not session_id:
            return
        self._writer.submit(lambda store: "job" if perception.request_processing(store.conn, session_id, final=final) else None)

    def _record(self, source: str, kind: str, payload: dict) -> None:
        if self._writer is None:
            return
        session = self._session_id
        self._writer.submit(lambda store: store.ledger.append(source, kind, payload, session_id=session) and None)

    # -- configuración (hermes memory setup) ---------------------------------

    def get_config_schema(self) -> List[Dict[str, Any]]:
        return embeddings.config_schema()

    def save_config(self, values: Dict[str, Any], hermes_home: str) -> None:
        embeddings.save_config(values, hermes_home)

    def get_status_config(self, provider_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        # `hermes memory status` lo llama sin initialize(): el home sale del perfil activo.
        return {"data": str(paths.db_path(self._home)), **embeddings.load_config(self._home)}


def _author(author_id: Any, author_name: Any, is_bot: Any) -> Optional[dict]:
    if author_id is None and author_name is None:
        return None
    return {"id": author_id, "name": author_name, "is_bot": bool(is_bot)}
