"""Procesador cognitivo (§48): una llamada LLM por tramo de conversación.

Recibe los turnos sin procesar de una sesión (más un poco de contexto, el episodio abierto y los
threads activos) y devuelve la experiencia organizada: episodios, threads, items de memoria,
entidades, relaciones y pendientes resueltos. Sale por la tarea ``cognitive_processor`` del
selector de Hermes (A9).

En el prompt los ids largos se reemplazan por alias cortos (T1, I1, E) para ahorrar tokens y
evitar que el modelo copie mal un id; ``ProcessorInput`` guarda el mapeo de vuelta.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Optional

from . import llm
from .perception import _text, occurred_at
from .textutil import clip

MAX_NEW_TURNS = 12
CONTEXT_TURNS = 2
MAX_THREADS = 12
MAX_OPEN_ITEMS = 5

ITEM_TYPES = ("decision", "conclusion", "fact", "hypothesis", "question", "unresolved", "commitment",
              "preference", "procedure", "idea", "observation")
OPEN_TYPES = ("question", "unresolved", "commitment")
ENTITY_KINDS = ("person", "project", "place", "concept", "artifact", "organization")
RELATIONS = ("IS_A", "PART_OF", "RELATED_TO", "BRANCH_OF", "DERIVED_FROM", "REFINES", "SUPPORTS", "CONTRADICTS",
             "SUPERSEDES", "CAUSED", "LED_TO", "DEPENDS_ON", "DECIDED_IN", "QUESTION_ABOUT", "APPLIES_TO",
             "MENTIONS", "INVOLVES", "REOPENED_BY", "RESOLVES", "INSPIRED")
THREAD_STATUSES = ("ACTIVE", "PARKED", "RESOLVED", "MERGED")


@dataclass
class TurnView:
    seq: int
    event_id: str
    occurred_at: str
    user: str
    assistant: str
    tools: list
    salience: str


@dataclass
class ProcessorInput:
    session_id: Optional[str]
    new_turns: list
    context_turns: list
    open_episode: Optional[dict]
    threads: list                       # [{alias, thread_id, title, status, summary, last_active_at, open_items}]
    final: bool = False
    item_aliases: dict = field(default_factory=dict)    # "I1" -> item_id
    thread_aliases: dict = field(default_factory=dict)  # "T1" -> thread_id

    @property
    def seq_to_event(self) -> dict:
        return {t.seq: t.event_id for t in self.new_turns + self.context_turns}


def _turn_view(row: sqlite3.Row) -> TurnView:
    payload = json.loads(row["payload"])
    tools = []
    for msg in payload.get("messages") or []:
        for call in msg.get("tool_calls") or []:
            name = (call.get("function") or {}).get("name") if isinstance(call, dict) else None
            if name:
                tools.append(name)
    return TurnView(row["seq"], row["event_id"], occurred_at(row, payload), _text(payload.get("user")),
                    _text(payload.get("assistant")), tools, row["salience"] if "salience" in row.keys() else "light")


def build_input(conn: sqlite3.Connection, session_id: Optional[str], *, final: bool = False) -> Optional[ProcessorInput]:
    pending = conn.execute(
        "SELECT e.*, t.salience FROM turn_annotations t JOIN events e ON e.event_id = t.event_id "
        "WHERE t.session_id IS ? AND t.processed_at IS NULL ORDER BY t.seq LIMIT ?",
        (session_id, MAX_NEW_TURNS),
    ).fetchall()
    if not pending:
        return None
    context = conn.execute(
        "SELECT e.*, t.salience FROM turn_annotations t JOIN events e ON e.event_id = t.event_id "
        "WHERE t.session_id IS ? AND t.processed_at IS NOT NULL AND t.seq < ? ORDER BY t.seq DESC LIMIT ?",
        (session_id, pending[0]["seq"], CONTEXT_TURNS),
    ).fetchall()
    open_episode = conn.execute(
        "SELECT episode_id, title, summary FROM episodes WHERE session_id IS ? AND status = 'open' "
        "ORDER BY end_seq DESC LIMIT 1", (session_id,),
    ).fetchone()
    more_pending = conn.execute(
        "SELECT COUNT(*) FROM turn_annotations WHERE session_id IS ? AND processed_at IS NULL", (session_id,),
    ).fetchone()[0] > len(pending)

    thread_rows = conn.execute(
        "SELECT thread_id, title, status, summary, last_active_at FROM threads "
        "WHERE status NOT IN ('MERGED', 'ARCHIVED') ORDER BY "
        "(thread_id IN (SELECT thread_id FROM episode_threads et JOIN episodes e ON e.episode_id = et.episode_id "
        " WHERE e.session_id IS ?)) DESC, last_active_at DESC LIMIT ?",
        (session_id, MAX_THREADS),
    ).fetchall()
    inp = ProcessorInput(session_id, [_turn_view(r) for r in pending], [_turn_view(r) for r in reversed(context)],
                         dict(open_episode) if open_episode else None, [], final=final and not more_pending)
    item_n = 0
    for n, row in enumerate(thread_rows, 1):
        alias = f"T{n}"
        inp.thread_aliases[alias] = row["thread_id"]
        open_items = []
        for item in conn.execute(
            "SELECT item_id, type, content FROM memory_items WHERE thread_id = ? AND status = 'open' "
            "ORDER BY occurred_at DESC LIMIT ?", (row["thread_id"], MAX_OPEN_ITEMS),
        ):
            item_n += 1
            inp.item_aliases[f"I{item_n}"] = item["item_id"]
            open_items.append({"alias": f"I{item_n}", "type": item["type"], "content": item["content"]})
        inp.threads.append({**dict(row), "alias": alias, "open_items": open_items})
    return inp


INSTRUCTIONS = """Eres el procesador cognitivo de una entidad con memoria de largo plazo. Recibes turnos nuevos de una conversación entre Jorge (el usuario) y el asistente. Tu trabajo es organizar esa experiencia para recordarla dentro de meses o años, no responderla.

1. segments: divide los turnos nuevos en episodios. Un episodio es una unidad de sentido: un tema tratado de corrido. Cada turno nuevo va en exactamente un segmento, en orden. Si el primer tramo continúa el episodio abierto, usa episode="E"; si no, "nuevo". closes=true si el episodio ya terminó (cambio de tema, despedida, objetivo cumplido). Título corto y concreto; resumen de 1 a 3 frases con lo que pasó y lo que se decidió.
2. threads de cada segmento (1 a 3): un thread es una línea de trabajo o interés que puede durar meses (ej. "Arquitectura de memoria", "Viaje a Huaraz"). Usa los existentes (T1, T2…) cuando corresponda; la conversación salta entre temas y vuelve, así que un tema retomado es el MISMO thread. Crea uno nuevo solo si es una línea realmente distinta, con ref "nuevo:<slug>" y un título estable (no la pregunta puntual). role "primary" para el principal.
3. items: lo que valga la pena recordar dentro de meses. Tipos: decision, conclusion, fact, hypothesis, question, unresolved (pendiente), commitment, preference, procedure, idea, observation. content autocontenido y en español (entendible sin la conversación). subject: de qué trata, corto. value: el valor puntual si aplica (la opción elegida, lo preferido). holder: quién lo sostiene — "user" si es de Jorge (lo dijo, lo prefiere, lo decidió), "self" si es una conclusión propia del asistente, "world" si es un hecho general, "person:<Nombre>" si es de otra persona. Nunca conviertas lo que piensa Jorge en "self". turns: los #seq de evidencia. segment: índice (desde 0) del segmento. No extraigas charla trivial ni cosas que solo importan en el momento.
4. closed_items: pendientes o preguntas existentes (I1, I2…) que estos turnos resolvieron.
5. entities: personas, proyectos, lugares, conceptos clave, artefactos y organizaciones mencionados.
6. links: relaciones útiles entre nodos. Nodos: item:<índice en tu lista items>, episode:<índice de segmento>, entity:<nombre>, T<n>, nuevo:<slug>, I<n>. Relaciones: IS_A, PART_OF, RELATED_TO, BRANCH_OF, DERIVED_FROM, REFINES, SUPPORTS, CONTRADICTS, SUPERSEDES, CAUSED, LED_TO, DEPENDS_ON, QUESTION_ABOUT, APPLIES_TO, INVOLVES, INSPIRED.
7. thread_updates: solo si un thread cambió de estado (RESOLVED si se terminó del todo, PARKED si se dejó en pausa a propósito, MERGED con merge_into si era el mismo que otro) o si su resumen general cambió.
8. boundary: probabilidad (0 a 1) de que la sesión haya terminado y de que el último episodio haya terminado.

Responde solo con JSON."""

SCHEMA = {
    "type": "object",
    "required": ["segments", "items"],
    "properties": {
        "segments": {"type": "array", "items": {"type": "object", "required": ["turns", "title", "summary", "threads"],
            "properties": {
                "episode": {"type": "string"}, "title": {"type": "string"}, "summary": {"type": "string"},
                "turns": {"type": "array", "items": {"type": "integer"}}, "closes": {"type": "boolean"},
                "threads": {"type": "array", "items": {"type": "object", "required": ["ref"], "properties": {
                    "ref": {"type": "string"}, "role": {"type": "string", "enum": ["primary", "secondary"]}}}},
                "importance": {"type": "number"}, "confidence": {"type": "number"}}}},
        "new_threads": {"type": "array", "items": {"type": "object", "required": ["ref", "title"], "properties": {
            "ref": {"type": "string"}, "title": {"type": "string"}, "summary": {"type": "string"}}}},
        "thread_updates": {"type": "array", "items": {"type": "object", "required": ["ref"], "properties": {
            "ref": {"type": "string"}, "status": {"type": "string", "enum": list(THREAD_STATUSES)},
            "summary": {"type": "string"}, "merge_into": {"type": "string"}}}},
        "items": {"type": "array", "items": {"type": "object", "required": ["type", "content", "holder"], "properties": {
            "type": {"type": "string", "enum": list(ITEM_TYPES)}, "content": {"type": "string"},
            "subject": {"type": "string"}, "value": {"type": "string"}, "holder": {"type": "string"},
            "turns": {"type": "array", "items": {"type": "integer"}}, "segment": {"type": "integer"},
            "confidence": {"type": "number"}, "importance": {"type": "number"}}}},
        "closed_items": {"type": "array", "items": {"type": "object", "required": ["item"], "properties": {
            "item": {"type": "string"}, "turn": {"type": "integer"}, "reason": {"type": "string"}}}},
        "entities": {"type": "array", "items": {"type": "object", "required": ["name", "kind"], "properties": {
            "name": {"type": "string"}, "kind": {"type": "string", "enum": list(ENTITY_KINDS)},
            "aliases": {"type": "array", "items": {"type": "string"}},
            "segments": {"type": "array", "items": {"type": "integer"}}}}},
        "links": {"type": "array", "items": {"type": "object", "required": ["source", "relation", "target"], "properties": {
            "source": {"type": "string"}, "relation": {"type": "string", "enum": [r for r in RELATIONS
                                                                                   if r not in ("MENTIONS", "DECIDED_IN", "REOPENED_BY", "RESOLVES")]},
            "target": {"type": "string"}, "confidence": {"type": "number"}}}},
        "boundary": {"type": "object", "properties": {
            "p_end_session": {"type": "number"}, "p_end_episode": {"type": "number"}}},
    },
}


def render(inp: ProcessorInput) -> str:
    lines = []
    if inp.threads:
        lines.append("THREADS EXISTENTES")
        for t in inp.threads:
            lines.append(f"{t['alias']} · {t['title']} [{t['status']}, última actividad {(t['last_active_at'] or '')[:10]}]"
                         + (f" — {clip(t['summary'], 240)}" if t.get("summary") else ""))
            for item in t["open_items"]:
                lines.append(f"   {item['alias']} ({item['type']}) {clip(item['content'], 200)}")
    else:
        lines.append("THREADS EXISTENTES: ninguno todavía")
    if inp.open_episode:
        lines.append(f"\nEPISODIO ABIERTO (E): {inp.open_episode['title']} — {clip(inp.open_episode.get('summary') or '', 300)}")
    if inp.context_turns:
        lines.append("\nCONTEXTO (ya procesado, no lo segmentes)")
        lines.extend(_render_turn(t, user_limit=500, assistant_limit=400) for t in inp.context_turns)
    lines.append("\nTURNOS NUEVOS")
    lines.extend(_render_turn(t) for t in inp.new_turns)
    if inp.final:
        lines.append("\n(La sesión terminó: cierra todos los episodios.)")
    return "\n".join(lines)


def _render_turn(t: TurnView, user_limit: int = 1500, assistant_limit: int = 1200) -> str:
    tools = f"\n   (usó herramientas: {', '.join(sorted(set(t.tools)))})" if t.tools else ""
    return (f"[#{t.seq}] {t.occurred_at[:16].replace('T', ' ')}\n   Jorge: {clip(t.user, user_limit)}\n"
            f"   Asistente: {clip(t.assistant, assistant_limit)}{tools}")


def process(inp: ProcessorInput) -> tuple[dict, llm.LlmResult]:
    result = llm.complete_structured(
        "cognitive_processor", instructions=INSTRUCTIONS, text=render(inp), json_schema=SCHEMA,
        schema_name="cognitive_processor_output", purpose="procesar tramo de conversación",
    )
    data = result.parsed if isinstance(result.parsed, dict) else _loads(result.text)
    return normalize(data, inp), result


def _loads(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1]) if start >= 0 else {}


def _prob(value: Any, default: float = 0.5) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return default


def normalize(data: dict, inp: ProcessorInput) -> dict:
    """Valida y repara la salida: refs inválidas fuera, cada turno nuevo en exactamente un segmento."""
    new_seqs = [t.seq for t in inp.new_turns]
    valid_seqs = set(new_seqs) | {t.seq for t in inp.context_turns}
    new_thread_refs = {}
    for nt in data.get("new_threads") or []:
        ref = str(nt.get("ref") or "").strip()
        if ref and nt.get("title"):
            ref = ref if ref.startswith("nuevo:") else f"nuevo:{ref}"
            new_thread_refs[ref] = {"ref": ref, "title": clip(str(nt["title"]), 120),
                                    "summary": clip(str(nt.get("summary") or ""), 600)}

    def thread_ref(ref: str) -> Optional[str]:
        ref = str(ref or "").strip()
        if ref in inp.thread_aliases or ref in new_thread_refs:
            return ref
        if ref.startswith("nuevo:") or ref.startswith("new:"):
            ref = "nuevo:" + ref.split(":", 1)[1]
            new_thread_refs.setdefault(ref, {"ref": ref, "title": ref.split(":", 1)[1].replace("-", " ").strip()[:120]
                                             or "Sin título", "summary": ""})
            return ref
        return None

    segments, assigned = [], set()
    for seg in data.get("segments") or []:
        turns = list(dict.fromkeys(int(s) for s in seg.get("turns") or [] if isinstance(s, (int, float))
                                   and int(s) in new_seqs and int(s) not in assigned))
        if not turns:
            continue
        assigned.update(turns)
        threads, seen = [], set()
        for th in seg.get("threads") or []:
            ref = thread_ref(th.get("ref") if isinstance(th, dict) else th)
            if ref and ref not in seen:
                seen.add(ref)
                threads.append({"ref": ref, "role": th.get("role", "secondary") if isinstance(th, dict) else "secondary"})
        if threads and not any(t["role"] == "primary" for t in threads):
            threads[0]["role"] = "primary"
        segments.append({
            "episode": "E" if str(seg.get("episode", "")).upper() == "E" and inp.open_episode and not segments else "nuevo",
            "title": clip(str(seg.get("title") or "Sin título"), 120),
            "summary": clip(str(seg.get("summary") or ""), 800),
            "turns": sorted(turns), "closes": bool(seg.get("closes")) or inp.final,
            "threads": threads, "importance": _prob(seg.get("importance")), "confidence": _prob(seg.get("confidence"), 0.8),
        })
    missing = [s for s in new_seqs if s not in assigned]
    if missing:
        if segments:
            segments[-1]["turns"] = sorted(segments[-1]["turns"] + missing)
        else:
            segments.append({"episode": "E" if inp.open_episode else "nuevo", "title": "Conversación", "summary": "",
                             "turns": missing, "closes": inp.final, "threads": [], "importance": 0.3,
                             "confidence": 0.3})
    segments.sort(key=lambda s: s["turns"][0])
    if inp.final:
        for seg in segments:
            seg["closes"] = True

    items = []
    for item in data.get("items") or []:
        kind = str(item.get("type") or "").lower()
        content = str(item.get("content") or "").strip()
        if kind not in ITEM_TYPES or not content:
            continue
        holder = str(item.get("holder") or "user").strip()
        if holder not in ("user", "self", "world") and not holder.startswith("person:"):
            holder = "user"
        turns = [int(s) for s in item.get("turns") or [] if isinstance(s, (int, float)) and int(s) in valid_seqs]
        seg_index = item.get("segment")
        if not isinstance(seg_index, int) or not 0 <= seg_index < len(segments):
            seg_index = next((i for i, s in enumerate(segments) if set(turns) & set(s["turns"])), len(segments) - 1)
        items.append({"type": kind, "content": clip(content, 1000), "subject": clip(str(item.get("subject") or ""), 160) or None,
                      "value": clip(str(item.get("value") or ""), 300) or None, "holder": holder, "turns": turns,
                      "segment": seg_index, "confidence": _prob(item.get("confidence"), 0.8),
                      "importance": _prob(item.get("importance"))})

    closed = []
    for c in data.get("closed_items") or []:
        alias = str(c.get("item") or "").strip()
        if alias in inp.item_aliases:
            turn = c.get("turn") if isinstance(c.get("turn"), int) and c.get("turn") in valid_seqs else new_seqs[-1]
            closed.append({"item_id": inp.item_aliases[alias], "turn": turn, "reason": clip(str(c.get("reason") or ""), 300)})

    entities = []
    for ent in data.get("entities") or []:
        name = str(ent.get("name") or "").strip()
        kind = str(ent.get("kind") or "concept").lower()
        if name:
            segs = [s for s in ent.get("segments") or [] if isinstance(s, int) and 0 <= s < len(segments)]
            entities.append({"name": clip(name, 120), "kind": kind if kind in ENTITY_KINDS else "concept",
                             "aliases": [clip(str(a), 120) for a in ent.get("aliases") or [] if str(a).strip()][:5],
                             "segments": segs or list(range(len(segments)))})

    links = []
    for link in data.get("links") or []:
        relation = str(link.get("relation") or "").upper()
        if relation in RELATIONS and link.get("source") and link.get("target"):
            links.append({"source": str(link["source"]), "relation": relation, "target": str(link["target"]),
                          "confidence": _prob(link.get("confidence"), 0.7)})

    updates = []
    for up in data.get("thread_updates") or []:
        ref = thread_ref(up.get("ref"))
        if not ref:
            continue
        status = str(up.get("status") or "").upper() or None
        updates.append({"ref": ref, "status": status if status in THREAD_STATUSES else None,
                        "summary": clip(str(up.get("summary") or ""), 600) or None,
                        "merge_into": thread_ref(up.get("merge_into")) if up.get("merge_into") else None})

    boundary = data.get("boundary") or {}
    return {"segments": segments, "new_threads": list(new_thread_refs.values()), "thread_updates": updates,
            "items": items, "closed_items": closed, "entities": entities, "links": links,
            "boundary": {"p_end_session": _prob(boundary.get("p_end_session"), 0.0),
                         "p_end_episode": _prob(boundary.get("p_end_episode"), 0.0)}}
