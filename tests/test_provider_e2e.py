"""El provider contra el MemoryManager real de Hermes, con un HERMES_HOME temporal."""

import json

from helpers import TempHomeTest

from agent.memory_manager import MemoryManager

from hermes_cognitive import runtime
from hermes_cognitive.ledger import BLOB_THRESHOLD
from hermes_cognitive.provider import CognitiveProvider
from hermes_cognitive.store import open_for_home


def _messages(user, answer, tool_output="archivo.txt"):
    return [
        {"role": "system", "content": "sistema"},
        {"role": "user", "content": "turno anterior"},
        {"role": "assistant", "content": "respuesta anterior"},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"ls"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": tool_output},
        {"role": "assistant", "content": answer},
    ]


class ProviderE2ETest(TempHomeTest):
    def _events(self):
        store = open_for_home(self.home)
        rows = [dict(r) for r in store.ledger.iter_events()]
        verified = store.ledger.verify()
        store.close()
        return rows, verified

    def test_full_session_lands_in_ledger_through_memory_manager(self):
        mgr = MemoryManager()
        mgr.add_provider(CognitiveProvider())
        mgr.initialize_all(session_id="s-1", platform="cli", agent_context="primary", hermes_home=str(self.home))
        mgr.on_turn_start(1, "¿qué hay en la carpeta?", model="gpt-6-luna", platform="cli")
        mgr.sync_all("¿qué hay en la carpeta?", "Hay un archivo.", session_id="s-1",
                     messages=_messages("¿qué hay en la carpeta?", "Hay un archivo."))
        mgr.on_memory_write("add", "user", "Jorge prefiere respuestas en español",
                            {"write_origin": "tool", "session_id": "s-1"})
        mgr.flush_pending(timeout=10)
        mgr.on_session_end([{"role": "user", "content": "x"}])
        mgr.shutdown_all()

        rows, verified = self._events()
        self.assertTrue(verified.ok, verified.reason)
        kinds = [r["kind"] for r in rows]
        self.assertEqual(kinds[0], "genesis")
        for expected in ("session_start", "turn", "builtin_user_add", "session_end"):
            self.assertIn(expected, kinds)

        turn = next(r for r in rows if r["kind"] == "turn")
        payload = json.loads(turn["payload"])
        self.assertEqual(turn["model"], "gpt-6-luna")
        self.assertEqual(turn["session_id"], "s-1")
        self.assertEqual(turn["turn_index"], 1)
        self.assertEqual(payload["tool_calls"], 1)
        # Solo el turno actual, no la conversación entera.
        self.assertEqual([m["role"] for m in payload["messages"]], ["user", "assistant", "tool", "assistant"])

    def test_subagent_and_cron_contexts_never_write(self):
        for context in ("subagent", "cron", "flush"):
            provider = CognitiveProvider()
            provider.initialize("s-x", hermes_home=str(self.home), agent_context=context)
            provider.sync_turn("hola", "chau", session_id="s-x", messages=_messages("hola", "chau"))
            provider.shutdown()
        rows, _ = self._events()
        self.assertEqual([r["kind"] for r in rows], ["genesis"])

    def test_big_tool_output_is_offloaded_to_a_blob(self):
        provider = CognitiveProvider()
        provider.initialize("s-2", hermes_home=str(self.home), agent_context="primary", platform="cli")
        provider.on_turn_start(1, "lee el log")
        provider.sync_turn("lee el log", "listo", session_id="s-2",
                           messages=_messages("lee el log", "listo", tool_output="L" * (BLOB_THRESHOLD * 2)))
        provider.shutdown()
        rows, verified = self._events()
        self.assertTrue(verified.ok)
        self.assertGreaterEqual(verified.blobs_checked, 1)

    def test_turn_records_the_model_hermes_actually_called(self):
        provider = CognitiveProvider()
        provider.initialize("s-4", hermes_home=str(self.home), agent_context="primary")
        provider.on_turn_start(1, "hola")
        for _ in range(2):  # un turno con una herramienta = dos llamadas a la API
            runtime.record_api_request(session_id="s-4", provider="openai-codex", model="gpt-6-luna",
                                       response_model="gpt-6-luna-2026-09", usage={"input_tokens": 10, "output_tokens": 4})
        provider.sync_turn("hola", "chau", session_id="s-4")
        provider.shutdown()
        rows, _ = self._events()
        turn = next(r for r in rows if r["kind"] == "turn")
        api = json.loads(turn["payload"])["api"]
        self.assertEqual((turn["provider"], turn["model"]), ("openai-codex", "gpt-6-luna-2026-09"))
        self.assertEqual((api["calls"], api["usage"]["input_tokens"]), (2, 20))
        self.assertEqual(runtime.take_turn("s-4"), {})

    def test_turn_metadata_survives_overlapping_turns(self):
        provider = CognitiveProvider()
        provider.initialize("s-3", hermes_home=str(self.home), agent_context="primary")
        provider.on_turn_start(1, "primero", model="m-1")
        provider.on_turn_start(2, "segundo", model="m-2")  # el turno 2 empieza antes del sync del 1
        provider.sync_turn("primero", "a", session_id="s-3")
        provider.sync_turn("segundo", "b", session_id="s-3")
        provider.shutdown()
        rows, _ = self._events()
        turns = {json.loads(r["payload"])["user"]: r for r in rows if r["kind"] == "turn"}
        self.assertEqual((turns["primero"]["turn_index"], turns["primero"]["model"]), (1, "m-1"))
        self.assertEqual((turns["segundo"]["turn_index"], turns["segundo"]["model"]), (2, "m-2"))
