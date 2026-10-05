"""Tareas auxiliares que el plugin registra en el selector de Hermes (A9).

Aparecen en ``hermes model`` → modelos auxiliares. Sin ``provider``/``model`` en los defaults
quedan en ``auto``: heredan el modelo principal (hoy luna). El ajuste se hace en el selector,
nunca en el código.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass(frozen=True)
class AuxTask:
    key: str
    display_name: str
    description: str
    phase: str
    defaults: Dict[str, Any] = field(default_factory=dict)


AUX_TASKS = (
    AuxTask("cognitive_processor", "Cognitive processor",
            "episodios, threads, decisiones y open loops por turno", "F1",
            {"reasoning_effort": "low", "timeout": 120}),
    AuxTask("cognitive_rerank", "Cognitive rerank",
            "reranking e intención en recuperaciones profundas", "F1",
            {"reasoning_effort": "low", "timeout": 60}),
    AuxTask("cognitive_judge", "Cognitive judge",
            "contradicciones, reconsolidación y atención", "F2",
            {"reasoning_effort": "medium", "timeout": 120}),
    AuxTask("cognitive_reflection", "Cognitive reflection",
            "reflexión jerárquica, narrativa y self model (nocturno)", "F2",
            {"reasoning_effort": "high", "timeout": 600}),
    AuxTask("cognitive_continuity", "Cognitive continuity",
            "suite de continuidad para migraciones", "F3",
            {"reasoning_effort": "high", "timeout": 600}),
)

TASK_KEYS = frozenset(task.key for task in AUX_TASKS)
