"""Invariantes 1 y 9: todo lo derivado se rastrea hasta el ledger y lleva procedencia."""

from helpers import TempHomeTest

from hermes_cognitive.ids import ulid
from hermes_cognitive.provenance import ProvenanceError, insert_derived
from hermes_cognitive.store import open_for_home
from hermes_cognitive.storage.db import utc_now


class ProvenanceTest(TempHomeTest):
    def setUp(self):
        super().setUp()
        self.store = open_for_home(self.home)
        self.store.conn.execute(
            "CREATE TABLE demo (id TEXT PRIMARY KEY, claim TEXT, agent_id TEXT, source_event_ids TEXT, "
            "created_by TEXT, created_at TEXT, model TEXT, provider TEXT)"
        )
        self.event = self.store.ledger.append("turn", "turn", {"user": "prefiero el té"})

    def tearDown(self):
        self.store.close()
        super().tearDown()

    def _row(self, **overrides):
        row = {"id": ulid(), "claim": "Jorge prefiere té", "agent_id": self.store.agent_id,
               "source_event_ids": [self.event["event_id"]], "created_by": "test:v1", "created_at": utc_now()}
        row.update(overrides)
        return row

    def test_valid_row_is_accepted(self):
        insert_derived(self.store.conn, "demo", self._row())
        self.assertEqual(self.store.conn.execute("SELECT COUNT(*) FROM demo").fetchone()[0], 1)

    def test_missing_provenance_is_rejected(self):
        for field in ("agent_id", "source_event_ids", "created_by", "created_at"):
            with self.subTest(field=field), self.assertRaises(ProvenanceError):
                insert_derived(self.store.conn, "demo", self._row(**{field: None}))

    def test_sources_must_exist_in_the_ledger(self):
        with self.assertRaises(ProvenanceError):
            insert_derived(self.store.conn, "demo", self._row(source_event_ids=["NO-EXISTE"]))

    def test_llm_interpretations_must_name_the_model(self):
        with self.assertRaises(ProvenanceError):
            insert_derived(self.store.conn, "demo", self._row(created_by="llm:cognitive_processor"))
        insert_derived(self.store.conn, "demo", self._row(
            created_by="llm:cognitive_processor", model="gpt-6-luna", provider="openai-codex"))
