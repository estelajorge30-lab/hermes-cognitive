"""``CognitiveProvider``: el enchufe con Hermes (``memory.provider: cognitive``).

F0: captura cada turno y cada evento de sesión en el ledger, espejo de USER.md/MEMORY.md y
resultados de subagentes. Recuperación (``prefetch``) llega en F1 e identidad en el system
prompt en F3.

Contrato de Hermes respetado:
- ``sync_turn`` no bloquea: las escrituras van a un hilo propio creado con
  ``spawn_context_thread`` (conserva el scope del perfil).
- Solo escribe en contexto ``primary``; subagentes, cron y flush no escriben.
- Toda ruta sale del ``hermes_home`` recibido en ``initialize``.
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Any, Callable, Dict, List, Optional

from agent.memory_provider import MemoryProvider, spawn_context_thread

from . import embeddings, paths, runtime
from .capture import turn_payload
from .store import Store, open_for_home

logger = logging.getLogger(__name__)

_STOP = object()
WRITE_CONTEXTS = {"primary"}


class _Writer:
    """Un hilo, una conexión: todas las escrituras del provider pasan por aquí en orden."""

    def __init__(self, hermes_home: str):
        self._home = hermes_home
        self._queue: "queue.Queue[Any]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._store: Optional[Store] = None

    def start(self) -> None:
        self._thread = spawn_context_thread(self._run, name="cognitive-ledger-writer")
        self._thread.start()

    def submit(self, job: Callable[[Store], None]) -> None:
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
                job(self._store)
            except Exception:
                logger.exception("cognitive: falló una escritura en el ledger")
        self._store.close()


class CognitiveProvider(MemoryProvider):

    def __init__(self) -> None:
        self._home: Optional[str] = None
        self._writer: Optional[_Writer] = None
        self._session_id = ""
        self._turn_lock = threading.Lock()
        self._turns: Dict[str, Dict[str, Any]] = {}
        self._last_turn: Dict[str, Any] = {}

    @property
    def name(self) -> str:
        return "cognitive"

    def is_available(self) -> bool:
        return True  # solo stdlib + SQLite; nada que configurar para capturar

    def initialize(self, session_id: str, **kwargs) -> None:
        self._home = str(paths.resolve_home(kwargs.get("hermes_home")))
        self._session_id = session_id or ""
        if kwargs.get("agent_context", "primary") not in WRITE_CONTEXTS:
            return
        self._writer = _Writer(self._home)
        self._writer.start()
        meta = {key: kwargs.get(key) for key in (
            "platform", "agent_identity", "agent_context", "parent_session_id", "user_id", "user_name",
            "chat_id", "gateway_session_key", "session_title", "cwd",
        ) if kwargs.get(key) not in (None, "")}
        self._record("session", "session_start", meta)

    # -- captura -------------------------------------------------------------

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
        self._writer.submit(lambda store: store.ledger.append(
            "turn", "turn", payload, session_id=session, turn_index=turn_index, author=author,
            model=model, provider=api.get("provider"),
        ))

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

    def on_pre_compress(self, messages: List[Dict[str, Any]]) -> str:
        # Registro, no extracción: el original sigue en el ledger aunque Hermes comprima el contexto.
        self._record("session", "context_compression", {"messages_before": len(messages or [])})
        return ""

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        self._record("session", "session_end", {"messages": len(messages or [])})
        if self._writer is not None:
            self._writer.flush(timeout=5.0)

    def shutdown(self) -> None:
        if self._writer is not None:
            self._writer.stop()
            self._writer = None

    def _record(self, source: str, kind: str, payload: dict) -> None:
        if self._writer is None:
            return
        session = self._session_id
        self._writer.submit(lambda store: store.ledger.append(source, kind, payload, session_id=session))

    # -- superficie que llega en fases siguientes ----------------------------

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return []  # F1: cog_recall, cog_threads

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
