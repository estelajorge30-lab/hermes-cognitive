"""Invariante 2: la memoria interpretada nunca sustituye al registro histórico (§19–§20)."""

import json
import sqlite3
import threading

from helpers import TempHomeTest

from hermes_cognitive.ledger import BLOB_THRESHOLD, GENESIS_HASH
from hermes_cognitive.store import open_for_home
from hermes_cognitive.storage.db import migrate


class LedgerTest(TempHomeTest):
    def setUp(self):
        super().setUp()
        self.store = open_for_home(self.home)

    def tearDown(self):
        self.store.close()
        super().tearDown()

    def test_genesis_is_first_event_and_chain_starts_at_zero(self):
        first = self.store.ledger.tail(1)[0]
        self.assertEqual(first["seq"], 1)
        self.assertEqual(first["kind"], "genesis")
        self.assertEqual(first["prev_hash"], GENESIS_HASH)
        self.assertEqual(json.loads(first["payload"])["agent_id"], self.store.agent_id)

    def test_reopening_keeps_the_same_entity(self):
        agent_id = self.store.agent_id
        self.store.close()
        self.store = open_for_home(self.home)
        self.assertEqual(self.store.agent_id, agent_id)
        self.assertEqual(self.store.conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0], 1)

    def test_each_event_links_to_the_previous_hash(self):
        for i in range(5):
            self.store.ledger.append("turn", "turn", {"user": f"hola {i}"})
        rows = list(self.store.ledger.iter_events())
        for prev, row in zip(rows, rows[1:]):
            self.assertEqual(row["prev_hash"], prev["hash"])
        self.assertTrue(self.store.ledger.verify().ok)

    def test_ledger_rejects_update_and_delete(self):
        self.store.ledger.append("turn", "turn", {"user": "original"})
        with self.assertRaises(sqlite3.DatabaseError):
            self.store.conn.execute("UPDATE events SET payload = '{}' WHERE seq = 2")
        with self.assertRaises(sqlite3.DatabaseError):
            self.store.conn.execute("DELETE FROM events WHERE seq = 2")

    def test_verify_detects_tampering_even_without_triggers(self):
        self.store.ledger.append("turn", "turn", {"user": "lo que dije"})
        self.store.ledger.append("turn", "turn", {"user": "después"})
        conn = self.store.conn
        conn.execute("DROP TRIGGER events_append_only_update")
        conn.execute("UPDATE events SET payload = ? WHERE seq = 2", (json.dumps({"user": "lo que NO dije"}),))
        result = self.store.ledger.verify()
        self.assertFalse(result.ok)
        self.assertEqual(result.bad_seq, 2)

    def test_large_content_goes_to_blobs_and_stays_verifiable(self):
        big = "x" * (BLOB_THRESHOLD + 10)
        row = self.store.ledger.append("turn", "turn", {"tool_output": big, "small": "ok"})
        payload = json.loads(row["payload"])
        sha = payload["tool_output"]["$blob"]
        self.assertEqual(payload["small"], "ok")
        self.assertEqual(self.store.ledger.get_blob(sha).decode(), big)
        self.assertEqual(self.store.ledger.verify().blobs_checked, 1)

    def test_verify_detects_altered_blob(self):
        row = self.store.ledger.append("turn", "turn", {"tool_output": "y" * (BLOB_THRESHOLD + 1)})
        sha = json.loads(row["payload"])["tool_output"]["$blob"]
        self.store.conn.execute("DROP TRIGGER blobs_immutable_update")
        import zlib
        self.store.conn.execute("UPDATE blobs SET content = ? WHERE sha256 = ?", (zlib.compress(b"otro"), sha))
        self.assertFalse(self.store.ledger.verify().ok)

    def test_concurrent_writers_keep_a_single_valid_chain(self):
        def write(n):
            store = open_for_home(self.home)
            for i in range(20):
                store.ledger.append("turn", "turn", {"writer": n, "i": i})
            store.close()

        threads = [threading.Thread(target=write, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        result = self.store.ledger.verify()
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(result.events, 1 + 4 * 20)

    def test_migrations_are_idempotent(self):
        self.assertEqual(migrate(self.store.conn), [])
