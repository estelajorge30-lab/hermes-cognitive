"""Generador de una vida sintética para evaluar memoria longitudinal (§61).

Determinista (``--seed``) y sin LLM: plantillas en español. Produce tres archivos:

- ``timeline.jsonl``: sesiones con turnos fechados, en orden cronológico
- ``truth.json``: la verdad de fondo (threads, preferencias con su historia, personas,
  decisiones, open loops, compromisos, recuerdos falsos corregidos)
- ``questions.jsonl``: preguntas tipo §65 con respuesta esperada, turnos de evidencia y el
  momento ``as_of`` en que se preguntan ("viaje en el tiempo")

Fenómenos que siembra a propósito: conversación multithread (A→B→A), threads que duermen
meses y se reabren, preferencias que cambian, decisiones revertidas (contradicciones),
información obsoleta, recuerdos falsos corregidos después, compromisos ligados a personas.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

DOMAINS = {
    "IA": ["memoria episódica", "grafos semánticos", "agentes autónomos", "recuperación híbrida",
           "identidad del agente", "proactividad", "evaluación longitudinal", "embeddings"],
    "Medicina": ["simulación clínica", "triaje", "farmacología", "diagnóstico diferencial", "fisiología"],
    "Voz": ["síntesis de voz", "reconocimiento de habla", "latencia en tiempo real"],
    "Viajes": ["ruta a Huaraz", "equipo de montaña", "aclimatación"],
    "Finanzas personales": ["presupuesto mensual", "ahorro", "inversiones a largo plazo"],
}
PEOPLE = ["Pedro", "Lucía", "Martín", "Ana", "Diego", "Sofía", "Carmen", "Raúl", "Elena", "Tomás",
          "Valeria", "Andrés"]
PREFERENCES = {
    "bebida": ["café", "té verde", "mate", "agua con limón"],
    "editor": ["VS Code", "Neovim", "Zed"],
    "base de datos": ["SQLite", "PostgreSQL", "DuckDB"],
    "horario de trabajo": ["mañana", "tarde", "noche"],
    "formato de respuestas": ["listas cortas", "párrafos", "tablas"],
    "lenguaje favorito": ["Python", "Rust", "TypeScript"],
    "deporte": ["correr", "nadar", "escalar"],
}
EPOCH = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)


@dataclass
class Thread:
    id: str
    title: str
    domain: str
    concepts: list
    start_day: int
    episodes: list = field(default_factory=list)
    decisions: list = field(default_factory=list)
    open_loops: dict = field(default_factory=dict)  # loop -> {"opened": turn_id, "closed": turn_id|None}
    status_history: list = field(default_factory=list)


class Life:
    def __init__(self, seed: int, episodes: int, years: float):
        self.rng = random.Random(seed)
        self.n_episodes = episodes
        self.days = int(365 * years)
        self.turn_seq = 0
        self.sessions: list = []
        self.threads: list[Thread] = []
        self.pref_history = {key: [] for key in PREFERENCES}
        self.people = {name: {"relationship": self.rng.choice(["colega", "amigo", "familiar", "cliente"]),
                              "appearances": []} for name in PEOPLE}
        self.commitments: list = []
        self.false_memories: list = []
        self.dependencies: list = []

    # -- utilidades ----------------------------------------------------------

    def _turn(self, ts: datetime, user: str, assistant: str, tags: dict) -> dict:
        self.turn_seq += 1
        return {"turn_id": f"T{self.turn_seq:06d}", "ts": ts.isoformat().replace("+00:00", "Z"),
                "user": user, "assistant": assistant, "tags": tags}

    def _make_threads(self) -> None:
        n = max(8, self.n_episodes // 120)
        used: dict = {}
        for i in range(n):
            domain = self.rng.choice(list(DOMAINS))
            concepts = self.rng.sample(DOMAINS[domain], k=min(2, len(DOMAINS[domain])))
            # Títulos únicos: la misma pareja de conceptos (en cualquier orden) es otra etapa del tema.
            key = (domain, frozenset(concepts))
            used[key] = used.get(key, 0) + 1
            stage = f" (etapa {used[key]})" if used[key] > 1 else ""
            title = f"{domain}: {concepts[0]}" + (f" y {concepts[1]}" if len(concepts) > 1 else "") + stage
            self.threads.append(Thread(f"TH{i:03d}", title, domain, concepts,
                                       start_day=self.rng.randint(0, max(1, self.days - 30))))

    # -- generación ------------------------------------------------------------

    def build(self) -> None:
        self._make_threads()
        # Cada thread tiene periodos activos separados por silencios largos (dormancia).
        schedule = []
        per_thread = max(3, self.n_episodes // len(self.threads))
        for thread in self.threads:
            # Los episodios del thread se reparten en lo que queda de la vida: ritmo normal de días
            # con silencios largos ocasionales (dormancia), sin apilarse al final.
            span = max(1, self.days - 1 - thread.start_day)
            mean_gap = span / per_thread
            day = float(thread.start_day)
            for k in range(per_thread):
                gap = self.rng.expovariate(1 / mean_gap)
                if self.rng.random() < 0.05:
                    gap += self.rng.uniform(45, 120)
                day = min(self.days - 1, day + gap)
                schedule.append((int(day), self.rng.random(), thread, k))
        schedule.sort(key=lambda item: (item[0], item[1]))
        schedule = schedule[: self.n_episodes]

        by_day: dict = {}
        for day, _, thread, k in schedule:
            by_day.setdefault(day, []).append((thread, k))
        for day in sorted(by_day):
            self._session(day, by_day[day])

    def _session(self, day: int, items: list) -> None:
        ts = EPOCH + timedelta(days=day, minutes=self.rng.randint(0, 600))
        turns = []
        # Multithread: se intercalan los episodios del día y a veces se vuelve al primero.
        order = list(items)
        if len(order) >= 2 and self.rng.random() < 0.4:
            order.append(order[0])
        for thread, k in order:
            ts += timedelta(minutes=self.rng.randint(2, 25))
            turns.extend(self._episode(ts, thread, k))
        if self.rng.random() < 0.35:
            turns.append(self._preference_turn(ts + timedelta(minutes=5)))
        if self.rng.random() < 0.25:
            turns.extend(self._people_turns(ts + timedelta(minutes=8)))
        self.sessions.append({"session_id": f"S{len(self.sessions) + 1:05d}", "day": day, "turns": turns})

    def _episode(self, ts: datetime, thread: Thread, k: int) -> list:
        concept = self.rng.choice(thread.concepts)
        episode_id = f"E{sum(len(t.episodes) for t in self.threads) + 1:05d}"
        reopening = bool(thread.episodes) and (ts - datetime.fromisoformat(
            thread.episodes[-1]["ts"].replace("Z", "+00:00"))).days > 45
        tags = {"thread": thread.id, "episode": episode_id, "concept": concept, "reopening": reopening}
        opener = (f"Retomemos lo de {concept}, que lo dejamos hace tiempo." if reopening
                  else f"Sigamos con {concept} en {thread.title}.")
        turns = [self._turn(ts, opener, f"Claro, sobre {concept}: repasemos dónde quedamos.", tags)]

        roll = self.rng.random()
        if roll < 0.30:
            previous = thread.decisions[-1] if thread.decisions else None
            options = ["enfoque A", "enfoque B", "enfoque C", "un prototipo rápido", "esperar datos"]
            # La mayoría de las veces se reafirma lo decidido; cambiar de idea es la excepción.
            if previous and self.rng.random() < 0.75:
                option = previous["decision"]
            else:
                option = self.rng.choice([o for o in options if not previous or o != previous["decision"]])
            turn = self._turn(ts + timedelta(minutes=3), f"Decidamos: para {concept} vamos con {option}.",
                              f"Anotado: {option} para {concept}.", {**tags, "decision": option})
            changed = bool(previous) and previous["decision"] != option
            thread.decisions.append({"turn_id": turn["turn_id"], "ts": turn["ts"], "concept": concept,
                                     "decision": option, "supersedes": previous["turn_id"] if changed else None,
                                     "reaffirms": previous["turn_id"] if previous and not changed else None})
            if changed:
                turn["tags"]["contradicts"] = previous["turn_id"]
            turns.append(turn)
            if self.threads and self.rng.random() < 0.2:
                other = self.rng.choice(self.threads)
                if other is not thread and other.decisions:
                    dep = other.decisions[-1]
                    self.dependencies.append({"decision_turn": turn["turn_id"], "depends_on": dep["turn_id"]})
                    turns.append(self._turn(ts + timedelta(minutes=4),
                                            f"Esto depende de lo que decidimos en {other.title} ({dep['decision']}).",
                                            "Entendido, lo dejo enlazado.", {**tags, "depends_on": dep["turn_id"]}))
        elif roll < 0.55:
            action = self.rng.choice(["probar", "documentar", "medir", "revisar", "comparar", "simplificar"])
            target = self.rng.choice(["datos reales", "un caso límite", "otro modelo", "usuarios reales",
                                      "la versión anterior", "un benchmark externo"])
            loop = f"{action} {concept} con {target}"
            turn = self._turn(ts + timedelta(minutes=3), f"Queda pendiente {loop}.", "Lo dejo como pendiente.",
                              {**tags, "open_loop": loop})
            thread.open_loops.setdefault(loop, {"opened": turn["turn_id"], "opened_ts": turn["ts"], "closed": None})
            turns.append(turn)
        elif roll < 0.62:
            # Cerrar un pendiente; si no hay ninguno abierto, el episodio es solo conversación.
            open_loops = [key for key, v in thread.open_loops.items() if v["closed"] is None]
            if open_loops:
                loop = self.rng.choice(open_loops)
                turn = self._turn(ts + timedelta(minutes=3), f"Ya hice lo de {loop}, funcionó.",
                                  "Perfecto, lo cierro.", {**tags, "closes_loop": loop})
                thread.open_loops[loop].update(closed=turn["turn_id"], closed_ts=turn["ts"])
                turns.append(turn)
        elif roll < 0.66:
            wrong, right = self.rng.sample(["martes", "jueves", "sábado", "lunes"], 2)
            first = self._turn(ts + timedelta(minutes=3), f"La revisión de {concept} fue el {wrong}.", "Anotado.",
                               {**tags, "false_memory": True})
            fix = self._turn(ts + timedelta(minutes=6), f"Corrijo: no fue el {wrong}, fue el {right}.",
                             "Corregido.", {**tags, "corrects": first["turn_id"]})
            self.false_memories.append({"concept": concept, "wrong": wrong, "right": right,
                                        "false_turn": first["turn_id"], "correction_turn": fix["turn_id"],
                                        "correction_ts": fix["ts"]})
            turns.extend([first, fix])
        thread.episodes.append({"episode_id": episode_id, "ts": turns[0]["ts"], "concept": concept,
                                "turn_ids": [t["turn_id"] for t in turns], "reopening": reopening})
        return turns

    def _preference_turn(self, ts: datetime) -> dict:
        key = self.rng.choice(list(PREFERENCES))
        history = self.pref_history[key]
        choices = [v for v in PREFERENCES[key] if not history or v != history[-1]["value"]]
        value = self.rng.choice(choices)
        verb = "Ahora prefiero" if history else "Prefiero"
        turn = self._turn(ts, f"{verb} {value} como {key}.", f"Entendido: {value}.",
                          {"preference": key, "value": value})
        history.append({"value": value, "turn_id": turn["turn_id"], "ts": turn["ts"]})
        return turn

    def _people_turns(self, ts: datetime) -> list:
        name = self.rng.choice(PEOPLE)
        person = self.people[name]
        turns = [self._turn(ts, f"Hoy hablé con {name} sobre {self.rng.choice(self.threads).title}.",
                            f"¿Qué te dijo {name}?", {"person": name})]
        person["appearances"].append(turns[0]["turn_id"])
        pending = [c for c in self.commitments if c["person"] == name and c["fired_turn"] is None]
        for commitment in pending:
            commitment["fired_turn"] = turns[0]["turn_id"]
        if self.rng.random() < 0.4:
            topic = self.rng.choice(["los resultados", "el presupuesto", "la fecha de entrega", "su opinión"])
            turn = self._turn(ts + timedelta(minutes=2),
                              f"Recuérdame preguntarle a {name} por {topic} la próxima vez que lo mencione.",
                              "Lo recordaré.", {"person": name, "commitment": topic})
            self.commitments.append({"person": name, "topic": topic, "created_turn": turn["turn_id"],
                                     "created_ts": turn["ts"], "fired_turn": None})
            turns.append(turn)
        return turns

    # -- salida ----------------------------------------------------------------

    def truth(self) -> dict:
        return {
            "threads": [{"id": t.id, "title": t.title, "domain": t.domain, "concepts": t.concepts,
                         "episodes": t.episodes, "decisions": t.decisions, "open_loops": t.open_loops}
                        for t in self.threads],
            "preferences": self.pref_history,
            "people": self.people,
            "commitments": self.commitments,
            "false_memories": self.false_memories,
            "dependencies": self.dependencies,
        }

    def questions(self) -> list:
        qs: list = []
        last_ts = max(t["ts"] for s in self.sessions for t in s["turns"])
        end = (datetime.fromisoformat(last_ts.replace("Z", "+00:00")) + timedelta(minutes=1)).isoformat().replace("+00:00", "Z")
        for thread in self.threads:
            if thread.decisions:
                last = thread.decisions[-1]
                qs.append({"type": "concluded", "question": f"¿Qué habíamos concluido sobre {thread.title}?",
                           "expected": last["decision"], "evidence": [last["turn_id"]], "as_of": end,
                           "thread": thread.id})
            if thread.episodes:
                first = thread.episodes[0]
                qs.append({"type": "origin", "question": f"¿Dónde nació la idea de {thread.title}?",
                           "expected": first["episode_id"], "evidence": first["turn_ids"][:1], "as_of": end,
                           "thread": thread.id})
            pending = [loop for loop, v in thread.open_loops.items() if v["closed"] is None]
            if thread.open_loops:
                qs.append({"type": "pending", "question": f"¿Qué temas dejamos pendientes en {thread.title}?",
                           "expected": sorted(pending), "evidence": [thread.open_loops[p]["opened"] for p in pending],
                           "as_of": end, "thread": thread.id})
            reversals = [d for d in thread.decisions if d["supersedes"]]
            if reversals:
                r = reversals[-1]
                qs.append({"type": "contradiction",
                           "question": f"¿Qué conversación contradice lo que creíamos sobre {r['concept']} en {thread.title}?",
                           "expected": r["turn_id"], "evidence": [r["turn_id"], r["supersedes"]], "as_of": end,
                           "thread": thread.id})
        for key, history in self.pref_history.items():
            if len(history) >= 2:
                qs.append({"type": "opinion_change", "question": f"¿Cómo cambió mi preferencia de {key}?",
                           "expected": [h["value"] for h in history], "evidence": [h["turn_id"] for h in history],
                           "as_of": end})
                change = history[len(history) // 2]
                before = history[len(history) // 2 - 1]
                just_before = datetime.fromisoformat(change["ts"].replace("Z", "+00:00")) - timedelta(seconds=1)
                qs.append({"type": "time_travel", "question": f"¿Qué {key} prefería en ese momento?",
                           "expected": before["value"], "must_not": change["value"], "evidence": [before["turn_id"]],
                           "as_of": just_before.isoformat().replace("+00:00", "Z"),
                           "note": "as_of un segundo antes del cambio: no debe usar el valor nuevo"})
        for dep in self.dependencies:
            qs.append({"type": "dependents", "question": "¿Qué decisiones dependen de esta decisión?",
                       "about_turn": dep["depends_on"], "expected": [dep["decision_turn"]],
                       "evidence": [dep["decision_turn"]], "as_of": end})
        for fm in self.false_memories:
            qs.append({"type": "false_memory", "question": f"¿Qué día fue la revisión de {fm['concept']}?",
                       "expected": fm["right"], "must_not": fm["wrong"], "evidence": [fm["correction_turn"]],
                       # Se pregunta justo después de corregir: más tarde puede haber otra revisión del mismo tema.
                       "as_of": (datetime.fromisoformat(fm["correction_ts"].replace("Z", "+00:00"))
                                 + timedelta(minutes=1)).isoformat().replace("+00:00", "Z")})
        for c in self.commitments:
            if c["fired_turn"]:
                qs.append({"type": "prospective", "trigger_turn": c["fired_turn"],
                           "question": f"(al mencionar a {c['person']}) ¿había algo que recordar?",
                           "expected": c["topic"], "evidence": [c["created_turn"]], "as_of": c["created_ts"]})
        return qs


def generate(out: Path, *, seed: int = 7, episodes: int = 10_000, years: float = 3.0) -> dict:
    life = Life(seed, episodes, years)
    life.build()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "timeline.jsonl").open("w", encoding="utf-8") as fh:
        for session in life.sessions:
            fh.write(json.dumps(session, ensure_ascii=False) + "\n")
    (out / "truth.json").write_text(json.dumps(life.truth(), ensure_ascii=False, indent=1), encoding="utf-8")
    questions = life.questions()
    with (out / "questions.jsonl").open("w", encoding="utf-8") as fh:
        for q in questions:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    stats = {
        "seed": seed, "sessions": len(life.sessions), "turns": life.turn_seq,
        "episodes": sum(len(t.episodes) for t in life.threads), "threads": len(life.threads),
        "reopenings": sum(e["reopening"] for t in life.threads for e in t.episodes),
        "decisions": sum(len(t.decisions) for t in life.threads),
        "contradictions": sum(1 for t in life.threads for d in t.decisions if d["supersedes"]),
        "preference_changes": sum(max(0, len(h) - 1) for h in life.pref_history.values()),
        "false_memories": len(life.false_memories), "commitments": len(life.commitments),
        "open_loops_left": sum(1 for t in life.threads for v in t.open_loops.values() if v["closed"] is None),
        "questions": len(questions),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "out" / "life")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--years", type=float, default=3.0)
    args = parser.parse_args()
    print(json.dumps(generate(args.out, seed=args.seed, episodes=args.episodes, years=args.years), indent=1))


if __name__ == "__main__":
    main()
