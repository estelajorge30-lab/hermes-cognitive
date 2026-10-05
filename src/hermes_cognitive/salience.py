"""Salience gate (§49): decide cuánto procesamiento merece un turno, sin LLM.

- ``skip``: "ok", "gracias", "exacto", comandos — no aporta memoria
- ``light``: conversación normal — entra al episodio, sin trato especial
- ``deep``: decisiones, pendientes, preferencias, compromisos, ideas nuevas — adelanta el
  procesamiento cognitivo del episodio
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .textutil import normalize

TRIVIAL = re.compile(
    r"^(ok|okay|oki|dale|va|vale|listo|perfecto|genial|buenisimo|bien|si|sip|no|nop|claro|exacto|exactamente|"
    r"gracias|muchas gracias|mil gracias|de nada|(ja){1,}a?|(je){1,}|(ha){2,}|hola|buenas|chau|adios|nos vemos|"
    r"entendido|entiendo|ya|ah|aja|mmm+|uff|wow|top|joya|de una|sigue|continua|y|thanks|thx|yes|yep|cool|nice)"
    r"[\s!?.,:;~\-()*👍🙏😊🙌✨❤️🔥]*$",
    re.IGNORECASE,
)

DEEP_MARKERS = {
    "decision": r"\b(decid\w*|vamos con|elegimos|elijo|optamos|nos quedamos con|descart\w*|definimos)\b",
    "pending": r"\b(pendiente|falta|queda por|hay que|tenemos que|despues vemos|luego vemos|todo|por hacer)\b",
    "commitment": r"\b(recuerdame|acuerdate|no te olvides|me comprometo|prometo|la proxima vez)\b",
    "preference": r"\b(prefiero|me gusta|no me gusta|odio|me encanta|siempre uso|nunca uso)\b",
    "conclusion": r"\b(conclu\w*|en resumen|entonces queda|quedamos en|acordamos)\b",
    "idea": r"\b(idea|propongo|que tal si|se me ocurre|hipotesis|y si)\b",
    "problem": r"\b(problema|error|falla|bug|no funciona|se rompe)\b",
    "status": r"\b(donde estabamos|en que quedamos|retom\w*|sigamos con)\b",
    "person": r"\b(hable con|me dijo|le dije|reunion con)\b",
}
_DEEP = {name: re.compile(pattern) for name, pattern in DEEP_MARKERS.items()}

LONG_MESSAGE = 280


@dataclass
class Salience:
    level: str
    reasons: list = field(default_factory=list)


def assess(user_text: str, assistant_text: str = "", tool_calls: int = 0) -> Salience:
    user = (user_text or "").strip()
    if not user or user.startswith("/") or TRIVIAL.match(user):
        return Salience("skip", ["trivial"])
    user_norm = normalize(user)
    both = user_norm + " " + normalize(assistant_text or "")
    reasons = [name for name, pattern in _DEEP.items() if pattern.search(user_norm) or
               (name in ("decision", "conclusion", "pending") and pattern.search(both))]
    if len(user) >= LONG_MESSAGE:
        reasons.append("long")
    if tool_calls and len(assistant_text or "") > 200:
        reasons.append("tool_work")
    return Salience("deep" if reasons else "light", reasons)
