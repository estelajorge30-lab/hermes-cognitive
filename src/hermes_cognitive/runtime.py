"""Qué modelo respondió realmente cada turno (procedencia, A5).

Hermes no pasa el modelo al memory provider, pero el hook general ``post_api_request`` sí lo
trae en cada llamada. ``cognitive-hooks`` acumula aquí lo de cada sesión y el provider lo
consume al guardar el turno. Ambos plugins corren en el mismo proceso (``plugins.isolation``
por defecto, ``in_process``).
"""

from __future__ import annotations

import threading
from typing import Any, Dict

_lock = threading.Lock()
_by_session: Dict[str, Dict[str, Any]] = {}
_MAX_SESSIONS = 64


def record_api_request(*, session_id: str = "", provider: str = "", model: str = "",
                       response_model: Any = None, usage: Any = None, **_ignored) -> None:
    if not session_id:
        return
    with _lock:
        entry = _by_session.setdefault(session_id, {"api_calls": 0, "usage": {}})
        entry["api_calls"] += 1
        entry["provider"] = provider or entry.get("provider")
        entry["model"] = model or entry.get("model")
        if response_model:
            entry["response_model"] = response_model
        for key, value in (usage or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                entry["usage"][key] = entry["usage"].get(key, 0) + value
        while len(_by_session) > _MAX_SESSIONS:
            _by_session.pop(next(iter(_by_session)))


def take_turn(session_id: str) -> Dict[str, Any]:
    """Devuelve y limpia lo acumulado para la sesión (``{}`` si no hubo llamadas registradas)."""
    with _lock:
        return _by_session.pop(session_id, {}) if session_id else {}
