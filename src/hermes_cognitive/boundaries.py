"""Boundary detector (§9): P(fin de episodio), P(fin de sesión), P(cambio de thread).

Heurística barata por turno con las señales de §9; el procesador cognitivo da después su propia
estimación y los límites quedan revisables (``episodes.segmentation_version``). Las
probabilidades salen de una logística sobre la suma de pesos.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from .textutil import normalize

SIGNALS = {
    # (patrón, peso episodio, peso sesión, peso thread)
    "farewell": (r"\b(adios|chau|nos vemos|hasta (manana|luego|pronto)|manana seguimos|seguimos (manana|luego|despues)|"
                 r"buenas noches|me voy|por hoy es todo|eso es todo)\b", 2.5, 3.0, 0.5),
    "thanks_close": (r"^(gracias|muchas gracias|perfecto,? gracias|listo,? gracias)\b", 1.2, 1.0, 0.0),
    "topic_shift": (r"\b(ahora otra cosa|otra cosa|cambiando de tema|otro tema|aparte de eso|pasemos a|"
                    r"hablando de otra cosa|nueva pregunta)\b", 2.0, -0.5, 2.5),
    "goal_done": (r"\b(funciono|ya quedo|resuelto|listo,? ya|ya esta|solucionado|terminamos)\b", 1.5, 0.5, 0.5),
    "back_reference": (r"\b(volviendo a|lo de antes|como te decia|retomando|sobre lo que|eso que dijiste)\b",
                       -1.0, -1.0, 1.0),
    "follow_up": (r"^(y |pero |entonces |ademas |tambien |o sea)", -1.5, -1.5, -1.0),
}
_COMPILED = {name: (re.compile(p), we, ws, wt) for name, (p, we, ws, wt) in SIGNALS.items()}

BIAS = (-2.0, -3.0, -2.0)


@dataclass
class Boundary:
    p_end_episode: float
    p_end_session: float
    p_thread_change: float
    signals: list = field(default_factory=list)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _parse(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def assess(user_text: str, *, occurred_at: Optional[str] = None, previous_at: Optional[str] = None,
           open_loops: int = 0) -> Boundary:
    """Evalúa el turno *actual*: ¿terminó con él el episodio/la sesión?, ¿cambió de thread?"""
    text = normalize(user_text)
    episode, session, thread = BIAS
    signals = []
    for name, (pattern, we, ws, wt) in _COMPILED.items():
        if pattern.search(text):
            signals.append(name)
            episode, session, thread = episode + we, session + ws, thread + wt
    now, before = _parse(occurred_at), _parse(previous_at)
    if now and before:
        gap_h = (now - before).total_seconds() / 3600
        if now.date() != before.date():
            signals.append("day_change")
            episode, session, thread = episode + 1.0, session + 1.0, thread + 0.5
        if gap_h >= 2:
            signals.append("long_inactivity")
            episode, session, thread = episode + 1.5, session + 1.5, thread + 1.0
    if open_loops:
        signals.append("open_loops")
        episode, session = episode - 0.5 * min(open_loops, 3), session - 0.3 * min(open_loops, 3)
    return Boundary(round(_sigmoid(episode), 3), round(_sigmoid(session), 3), round(_sigmoid(thread), 3), signals)
