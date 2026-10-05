"""F1 de punta a punta con un procesador LLM simulado: turnos → episodios, threads, memoria, grafo,
recuperación. Incluye la conversación no lineal A→B→A (§7) y la reapertura tras meses (§8)."""

import json
import re
from dataclasses import dataclass, field

from helpers import TempHomeTest

from hermes_cognitive import embeddings, llm, perception, threads, tools, worker
from hermes_cognitive.processor import ProcessorInput, TurnView, normalize
from hermes_cognitive.retrieval import Retriever, classify
from hermes_cognitive.store import open_for_home


@dataclass
class _Usage:
    input_tokens: int = 100
    output_tokens: int = 50
    cost_usd: float = None


@dataclass
class _Result:
    parsed: dict
    text: str = ""
    provider: str = "fake"
    model: str = "fake-luna"
    usage: _Usage = field(default_factory=_Usage)


class ScriptedLlm:
    """Responde con la función del guion que toca, pasándole los #seq nuevos del prompt."""

    def __init__(self, *scripts):
        self.scripts = list(scripts)
        self.calls = []

    def complete_structured(self, **kwargs):
        text = kwargs["input"][0]["text"]
        new_part = text.split("TURNOS NUEVOS", 1)[1]
        seqs = [int(s) for s in re.findall(r"\[#(\d+)\]", new_part)]
        self.calls.append({"task": kwargs["task"], "text": text, "seqs": seqs})
        return _Result(parsed=self.scripts.pop(0)(seqs, text))


def first_session(seqs, text):
    a1, b1, a2 = seqs[0:2], seqs[2:3], seqs[3:]
    return {
        "segments": [
            {"episode": "nuevo", "title": "Unidad de memoria", "summary": "Se decidió que el episodio es la unidad.",
             "turns": a1, "closes": True, "threads": [{"ref": "nuevo:memoria", "role": "primary"}]},
            {"episode": "nuevo", "title": "Costo de la API", "summary": "Se estimó el costo por turno.",
             "turns": b1, "closes": True, "threads": [{"ref": "nuevo:costos", "role": "primary"}]},
            {"episode": "nuevo", "title": "Vuelta a la memoria", "summary": "Se volvió al tema de memoria.",
             "turns": a2, "closes": True, "threads": [{"ref": "nuevo:memoria", "role": "primary"}]},
        ],
        "new_threads": [{"ref": "nuevo:memoria", "title": "Arquitectura de memoria", "summary": "Cómo recuerda la entidad"},
                        {"ref": "nuevo:costos", "title": "Costos de API", "summary": "Cuánto cuesta cada turno"}],
        "items": [
            {"type": "decision", "content": "El episodio, no la sesión, es la unidad de memoria", "subject": "unidad de memoria",
             "value": "episodio", "holder": "user", "turns": [a1[1]], "segment": 0},
            {"type": "unresolved", "content": "Definir la política de decaimiento (decay)", "subject": "decay",
             "holder": "user", "turns": [a2[0]], "segment": 2},
            {"type": "fact", "content": "Cada turno normal cuesta una o dos llamadas", "subject": "costo por turno",
             "holder": "world", "turns": b1, "segment": 1},
            {"type": "preference", "content": "Jorge prefiere SQLite para empezar", "subject": "base de datos",
             "value": "SQLite", "holder": "user", "turns": [a2[0]], "segment": 2},
        ],
        "entities": [{"name": "SQLite", "kind": "artifact", "segments": [2]},
                     {"name": "Pedro", "kind": "person", "aliases": ["Pedrito"], "segments": [0]}],
        "links": [{"source": "item:3", "relation": "APPLIES_TO", "target": "nuevo:memoria"},
                  {"source": "episode:2", "relation": "REFINES", "target": "episode:0"},
                  {"source": "item:9", "relation": "SUPPORTS", "target": "nuevo:memoria"}],  # ref inválida: se ignora
        "boundary": {"p_end_session": 0.9},
    }


def months_later(seqs, text):
    alias = re.search(r"(T\d+) · Arquitectura de memoria", text).group(1)
    item = re.search(r"(I\d+) \(unresolved\) Definir la política", text).group(1)
    return {
        "segments": [{"episode": "nuevo", "title": "Decay resuelto", "summary": "Se definió el decay exponencial.",
                      "turns": seqs, "closes": True, "threads": [{"ref": alias, "role": "primary"}]}],
        "items": [{"type": "decision", "content": "El decay será exponencial con vida media de 120 días",
                   "subject": "decay", "value": "exponencial", "holder": "user", "turns": seqs[:1], "segment": 0}],
        "closed_items": [{"item": item, "turn": seqs[0], "reason": "se decidió"}],
        "entities": [{"name": "pedrito", "kind": "person", "segments": [0]}],
    }


class PipelineTest(TempHomeTest):
    def setUp(self):
        super().setUp()
        embeddings.save_config({"embedding_backend": "off"}, str(self.home))  # sin Ollama en las pruebas
        self.store = open_for_home(self.home)
        self.conn = self.store.conn

    def tearDown(self):
        llm.bind(None)
        self.store.close()
        super().tearDown()

    def _turn(self, session, user, assistant, when):
        row = self.store.ledger.append("turn", "turn", {"user": user, "assistant": assistant, "occurred_at": when},
                                       session_id=session)
        event = self.conn.execute("SELECT * FROM events WHERE seq = ?", (row["seq"],)).fetchone()
        return perception.on_turn_event(self.conn, event)

    def _first_session(self):
        turns = [
            ("Hablemos de la memoria de la entidad", "Claro."),
            ("Decidimos que el episodio es la unidad de memoria, no la sesión", "Anotado."),
            ("Ahora otra cosa: ¿cuánto cuesta cada turno en la API?", "Una o dos llamadas."),
            ("Volviendo a la memoria: queda pendiente el decay, y prefiero SQLite", "Entendido."),
            ("Gracias, mañana seguimos", "¡Hasta mañana!"),
        ]
        for i, (u, a) in enumerate(turns):
            self._turn("s1", u, a, f"2026-10-05T10:{i:02d}:00Z")
        perception.request_processing(self.conn, "s1", final=True)

    def test_nonlinear_conversation_keeps_thread_identity(self):
        fake = ScriptedLlm(first_session)
        llm.bind(fake)
        self._first_session()
        results = worker.drain(self.store, str(self.home))
        self.assertTrue(all(r["ok"] for r in results), results)
        self.assertEqual(len(fake.calls), 1)  # 5 turnos, 1 llamada
        self.assertEqual(fake.calls[0]["task"], "cognitive_processor")

        titles = {r["title"]: r for r in self.conn.execute("SELECT * FROM threads")}
        self.assertEqual(set(titles), {"Arquitectura de memoria", "Costos de API"})
        memoria = titles["Arquitectura de memoria"]["thread_id"]
        # A→B→A: los dos episodios de memoria cuelgan del MISMO thread
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM episode_threads WHERE thread_id = ?",
                                           (memoria,)).fetchone()[0], 2)
        # el turno de despedida (skip) también queda procesado, en el último segmento
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM turn_annotations WHERE processed_at IS NULL").fetchone()[0], 0)
        # procedencia: los items apuntan a eventos reales y nombran al modelo que interpretó
        item = self.conn.execute("SELECT * FROM memory_items WHERE type = 'decision'").fetchone()
        self.assertEqual((item["model"], item["provider"]), ("fake-luna", "fake"))
        self.assertTrue(item["created_by"].startswith("llm:cognitive_processor"))
        for event_id in json.loads(item["source_event_ids"]):
            self.assertIsNotNone(self.conn.execute("SELECT 1 FROM events WHERE event_id = ?", (event_id,)).fetchone())
        # la ref inválida del procesador no rompió nada; las válidas quedaron como aristas
        relations = {r["relation"] for r in self.conn.execute("SELECT relation FROM edges")}
        self.assertTrue({"PART_OF", "DECIDED_IN", "MENTIONS", "APPLIES_TO", "REFINES"} <= relations)
        # pensar también es experiencia: queda en el ledger
        cognition = [r for r in self.store.ledger.iter_events() if r["kind"] == "processed"]
        self.assertEqual(len(cognition), 1)
        self.assertTrue(self.store.ledger.verify().ok)

    def test_where_were_we_after_months(self):
        llm.bind(ScriptedLlm(first_session, months_later))
        self._first_session()
        worker.drain(self.store, str(self.home))
        threads.maintain(self.conn, now="2027-01-10T00:00:00Z")
        memoria = self.conn.execute("SELECT * FROM threads WHERE title = 'Arquitectura de memoria'").fetchone()
        self.assertEqual(memoria["status"], "DORMANT")

        retriever = Retriever(self.conn, db_key="test", hermes_home=str(self.home))
        query = "¿Dónde estábamos con la arquitectura de memoria?"
        self.assertEqual(classify(query), "status")
        status = retriever.recall(query)["threads"][0]
        self.assertEqual(status["title"], "Arquitectura de memoria")
        self.assertEqual([d["value"] for d in status["decided"]], ["episodio"])
        self.assertEqual([p["subject"] for p in status["pending"]], ["decay"])
        text, count = retriever.context_block(query)
        self.assertIn("Pendiente", text)
        self.assertGreater(count, 0)

        # Meses después se retoma: el thread se reabre y el pendiente se cierra
        self._turn("s2", "Retomemos la memoria: decidamos el decay, exponencial con vida media de 120 días",
                   "Perfecto.", "2027-01-15T09:00:00Z")
        perception.request_processing(self.conn, "s2", final=True)
        worker.drain(self.store, str(self.home))
        memoria = self.conn.execute("SELECT * FROM threads WHERE thread_id = ?", (memoria["thread_id"],)).fetchone()
        self.assertEqual(memoria["status"], "REOPENED")
        history = [r["to_status"] for r in self.conn.execute(
            "SELECT to_status FROM thread_status_history WHERE thread_id = ? ORDER BY id", (memoria["thread_id"],))]
        self.assertEqual(history, ["ACTIVE", "DORMANT", "REOPENED"])
        status = retriever.recall(query)["threads"][0]
        self.assertEqual(status["pending"], [])
        self.assertEqual(status["decided"][0]["value"], "exponencial")
        # "pedrito" se resolvió a la entidad existente por alias
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM entities WHERE kind = 'person'").fetchone()[0], 1)

        # Viaje en el tiempo: antes de retomarlo, el decay seguía pendiente
        past = retriever.recall(query, as_of="2026-12-01T00:00:00Z")["threads"][0]
        self.assertEqual([p["subject"] for p in past["pending"]], ["decay"])
        self.assertEqual([d["value"] for d in past["decided"]], ["episodio"])

    def test_tools_answer_with_json(self):
        llm.bind(ScriptedLlm(first_session))
        self._first_session()
        worker.drain(self.store, str(self.home))
        recall = json.loads(tools.handle("cog_recall", {"query": "¿qué decidimos sobre la unidad de memoria?"},
                                         hermes_home=str(self.home)))
        self.assertEqual(recall["intent"], "decisions")
        self.assertTrue(any("episodio" in r["content"] for r in recall["results"] if r["kind"] == "item"))
        listed = json.loads(tools.handle("cog_threads", {"status": "all"}, hermes_home=str(self.home)))
        self.assertEqual(len(listed["threads"]), 2)

    def test_two_processes_on_the_same_turns_do_not_duplicate_memory(self):
        from hermes_cognitive import consolidation, processor
        self._first_session()
        inp_a = processor.build_input(self.conn, "s1", final=True)
        inp_b = processor.build_input(self.conn, "s1", final=True)  # otro proceso leyó lo mismo
        out = normalize(first_session([t.seq for t in inp_a.new_turns], ""), inp_a)
        consolidation.apply(self.conn, self.store.agent_id, inp_a, out, created_by="llm:test", model="m", provider="p")
        with self.assertRaises(consolidation.StaleInput):
            consolidation.apply(self.conn, self.store.agent_id, inp_b, normalize(first_session(
                [t.seq for t in inp_b.new_turns], ""), inp_b), created_by="llm:test", model="m", provider="p")
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0], 3)

    def test_without_llm_the_job_waits_instead_of_failing(self):
        llm.bind(None)
        self._first_session()
        results = worker.drain(self.store, str(self.home))
        self.assertTrue(results[0]["deferred"])
        self.assertEqual(self.conn.execute("SELECT status, attempts FROM cog_jobs").fetchone()[:], ("pending", 0))

    def test_only_trivial_turns_need_no_llm_call(self):
        fake = ScriptedLlm()
        llm.bind(fake)
        self._turn("s3", "ok", "👍", "2026-10-05T10:00:00Z")
        self._turn("s3", "gracias", "De nada", "2026-10-05T10:01:00Z")
        perception.request_processing(self.conn, "s3", final=True)
        worker.drain(self.store, str(self.home))
        self.assertEqual(fake.calls, [])
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM turn_annotations WHERE processed_at IS NULL").fetchone()[0], 0)


class NormalizeTest(TempHomeTest):
    def _input(self):
        turns = [TurnView(s, f"ev{s}", f"2026-10-05T10:0{s}:00Z", "u", "a", [], "light") for s in (5, 6, 7)]
        return ProcessorInput("s", turns, [], None, [], thread_aliases={"T1": "th_x"}, item_aliases={"I1": "it_x"})

    def test_every_new_turn_lands_in_exactly_one_segment(self):
        out = normalize({"segments": [{"title": "a", "summary": "", "turns": [5, 5, 99], "threads": [{"ref": "T1"}]}],
                         "items": []}, self._input())
        self.assertEqual([s["turns"] for s in out["segments"]], [[5, 6, 7]])
        self.assertEqual(out["segments"][0]["threads"][0]["role"], "primary")

    def test_bad_values_are_repaired_or_dropped(self):
        out = normalize({"segments": [], "items": [
            {"type": "decision", "content": "x", "holder": "alguien raro", "turns": [99], "segment": 42},
            {"type": "inventado", "content": "y", "holder": "user"},
        ], "closed_items": [{"item": "I9"}, {"item": "I1", "turn": 6}],
            "links": [{"source": "item:0", "relation": "NO_EXISTE", "target": "T1"}]}, self._input())
        self.assertEqual(len(out["items"]), 1)
        self.assertEqual(out["items"][0]["holder"], "user")
        self.assertEqual(out["items"][0]["segment"], 0)
        self.assertEqual(out["closed_items"], [{"item_id": "it_x", "turn": 6, "reason": ""}])
        self.assertEqual(out["links"], [])
