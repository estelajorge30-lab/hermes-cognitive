"""Importador: state.db → ledger, idempotente y sin duplicar lo capturado en vivo."""

import json
import sqlite3
import time

from helpers import TempHomeTest

from hermes_cognitive.importer import import_state_db
from hermes_cognitive.store import open_for_home

SCHEMA = """
CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT NOT NULL, model TEXT, title TEXT,
  started_at REAL NOT NULL, ended_at REAL, end_reason TEXT, parent_session_id TEXT,
  profile_name TEXT, last_activity_at REAL);
CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL,
  content TEXT, tool_call_id TEXT, tool_calls TEXT, tool_name TEXT, timestamp REAL NOT NULL,
  finish_reason TEXT, reasoning TEXT, _compressed_summary INTEGER NOT NULL DEFAULT 0);
"""


class ImporterTest(TempHomeTest):
    def setUp(self):
        super().setUp()
        self.src_path = self.home / "source_state.db"
        self.src = sqlite3.connect(self.src_path)
        self.src.executescript(SCHEMA)
        self.store = open_for_home(self.home)

    def tearDown(self):
        self.src.close()
        self.store.close()
        super().tearDown()

    def _session(self, sid, *, ended=True, age=3600):
        t0 = time.time() - age
        self.src.execute("INSERT INTO sessions VALUES (?, 'cli', 'gpt-6-luna', 'demo', ?, ?, NULL, NULL, 'default', ?)",
                         (sid, t0, t0 + 60 if ended else None, t0 + 60))
        rows = [
            ("user", "hola", None, None), ("assistant", "", None, json.dumps([{"id": "c1"}])),
            ("tool", "resultado", "c1", None), ("assistant", "listo", None, None),
            ("user", "segunda pregunta", None, None), ("assistant", "segunda respuesta", None, None),
        ]
        for i, (role, content, tcid, calls) in enumerate(rows):
            self.src.execute("INSERT INTO messages (session_id, role, content, tool_call_id, tool_calls, timestamp) "
                             "VALUES (?, ?, ?, ?, ?, ?)", (sid, role, content, tcid, calls, t0 + i))
        self.src.execute("INSERT INTO messages (session_id, role, content, timestamp, _compressed_summary) "
                         "VALUES (?, 'user', 'RESUMEN SINTÉTICO', ?, 1)", (sid, t0 + 99))
        self.src.commit()

    def _turns(self):
        return [json.loads(r["payload"]) for r in self.store.ledger.iter_events() if r["kind"] == "turn"]

    def test_imports_turns_with_original_time_and_skips_synthetic_summaries(self):
        self._session("a")
        report = import_state_db(self.store, self.src_path)
        self.assertEqual((report.sessions_imported, report.turns), (1, 2))
        turns = self._turns()
        self.assertEqual([t["user"] for t in turns], ["hola", "segunda pregunta"])
        self.assertEqual(turns[0]["tool_calls"], 1)
        self.assertTrue(turns[0]["occurred_at"].endswith("Z"))
        self.assertNotIn("RESUMEN SINTÉTICO", json.dumps(turns, ensure_ascii=False))
        self.assertTrue(self.store.ledger.verify().ok)

    def test_reimport_is_idempotent(self):
        self._session("a")
        import_state_db(self.store, self.src_path)
        before = self.store.ledger.count()
        again = import_state_db(self.store, self.src_path)
        self.assertEqual(again.turns, 0)
        self.assertEqual(self.store.ledger.count(), before)

    def test_dry_run_writes_nothing(self):
        self._session("a")
        before = self.store.ledger.count()
        report = import_state_db(self.store, self.src_path, dry_run=True)
        self.assertEqual(report.turns, 2)
        self.assertEqual(self.store.ledger.count(), before)

    def test_live_captured_sessions_are_not_duplicated(self):
        self._session("a")
        self.store.ledger.append("turn", "turn", {"user": "hola"}, session_id="a")
        report = import_state_db(self.store, self.src_path)
        self.assertEqual((report.sessions_imported, report.sessions_skipped_live), (0, 1))

    def test_active_session_keeps_its_last_turn_for_later(self):
        self._session("live", ended=False, age=30)
        report = import_state_db(self.store, self.src_path)
        self.assertEqual(report.turns, 1)
        self.assertEqual([t["user"] for t in self._turns()], ["hola"])
