"""Percepción mínima: convierte lo que entrega Hermes en payloads del ledger."""

from __future__ import annotations

import copy
from typing import Any, Optional

# Campos de mensaje que forman parte de la experiencia. Lo demás (ids de UI, metadatos de
# render) es detalle técnico de Hermes y no se guarda.
MESSAGE_FIELDS = (
    "role", "content", "name", "tool_calls", "tool_call_id", "tool_name", "reasoning",
    "reasoning_content", "finish_reason",
)


def current_turn_slice(messages: Optional[list]) -> list[dict]:
    """Mensajes del turno recién terminado: desde el último mensaje de usuario hasta el final."""
    if not messages:
        return []
    start = 0
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], dict) and messages[index].get("role") == "user":
            start = index
            break
    return [_normalize(m) for m in messages[start:] if isinstance(m, dict)]


def _normalize(message: dict) -> dict:
    return {key: copy.deepcopy(message[key]) for key in MESSAGE_FIELDS if message.get(key) not in (None, "", [])}


def turn_payload(
    user_content: Any, assistant_content: Any, messages: Optional[list], meta: dict,
) -> dict:
    turn = current_turn_slice(messages)
    payload = {
        "user": user_content,
        "assistant": assistant_content,
        "messages": turn,
        "tool_calls": sum(len(m.get("tool_calls") or []) for m in turn),
    }
    payload.update({key: value for key, value in meta.items() if value not in (None, "")})
    return payload
