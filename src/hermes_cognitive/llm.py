"""Única puerta de salida a un LLM (A9).

Todo pasa por ``ctx.llm`` de Hermes con ``task=<tarea registrada>``: Hermes resuelve proveedor y
modelo según el selector (``hermes model``), pone la autenticación, los timeouts y los fallbacks.
Aquí no se importan SDKs de proveedores ni se leen llaves; ``tests/test_no_shortcuts.py`` lo
garantiza.

El plugin general ``cognitive-hooks`` llama a ``bind(ctx.llm)`` al registrarse; el memory provider
y los trabajos de fondo usan las funciones de este módulo.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Optional

from .tasks import AUX_TASKS, TASK_KEYS

_facade: Any = None


class LlmUnavailable(RuntimeError):
    """El plugin general no se cargó en este proceso, así que no hay ``ctx.llm``."""


class LlmTimeout(RuntimeError):
    """La llamada superó el tope de tiempo real; se reintenta más tarde."""


@dataclass
class LlmResult:
    """Respuesta + procedencia (A5): qué resolvió Hermes realmente para esta llamada."""

    task: str
    text: str
    parsed: Optional[Any]
    provider: str
    model: str
    usage: dict = field(default_factory=dict)


def bind(facade: Any) -> None:
    global _facade
    _facade = facade


def is_bound() -> bool:
    return _facade is not None


def _require(task: str) -> Any:
    if task not in TASK_KEYS:
        raise ValueError(f"tarea desconocida {task!r}; registra la tarea en tasks.py")
    if _facade is None:
        raise LlmUnavailable(
            "ctx.llm no está disponible: el plugin 'cognitive-hooks' no se cargó en este proceso "
            "(revisa `hermes plugins list`)"
        )
    return _facade


def _guard_seconds(task: str) -> float:
    """Tope de tiempo real: el doble del timeout de la tarea (el que se ajusta en el selector)."""
    configured = None
    try:
        from hermes_cli.config import load_config_readonly
        configured = ((load_config_readonly().get("auxiliary") or {}).get(task) or {}).get("timeout")
    except Exception:
        pass
    default = next((t.defaults.get("timeout") for t in AUX_TASKS if t.key == task), None)
    try:
        return 2 * float(configured or default or 120)
    except (TypeError, ValueError):
        return 240.0


def complete_structured(
    task: str, *, instructions: str, text: str, json_schema: Optional[dict] = None,
    schema_name: Optional[str] = None, purpose: Optional[str] = None,
) -> LlmResult:
    facade = _require(task)
    box: dict = {}

    def call() -> None:
        try:
            box["result"] = facade.complete_structured(
                instructions=instructions,
                input=[{"type": "text", "text": text}],
                json_schema=json_schema,
                json_mode=json_schema is None,
                schema_name=schema_name,
                task=task,
                purpose=purpose or task,
            )
        except BaseException as exc:  # se re-lanza en el hilo llamador
            box["error"] = exc

    # Hermes aplica el timeout de la tarea, pero un stream que queda abierto sin avanzar puede
    # colgar la llamada indefinidamente (visto en F1). La entidad no espera más que este tope:
    # el hilo colgado queda como daemon y el trabajo vuelve a la cola.
    worker = threading.Thread(target=call, name=f"cog-llm-{task}", daemon=True)
    worker.start()
    worker.join(_guard_seconds(task))
    if worker.is_alive():
        raise LlmTimeout(f"la tarea {task} no respondió en {_guard_seconds(task):.0f}s")
    if "error" in box:
        raise box["error"]
    result = box["result"]
    usage = result.usage
    return LlmResult(
        task=task,
        text=result.text,
        parsed=result.parsed,
        provider=result.provider,
        model=result.model,
        usage={"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
               "cost_usd": usage.cost_usd},
    )
