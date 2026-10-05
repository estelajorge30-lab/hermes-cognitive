"""Búsqueda vectorial: lo semánticamente cercano gana aunque no comparta palabras."""

import hashlib
from unittest import mock

from helpers import TempHomeTest

from hermes_cognitive import embeddings, vectors
from hermes_cognitive.store import open_for_home

# "Significado" de juguete: cada texto se proyecta a sus conceptos.
CONCEPTS = {"montaña": 0, "huaraz": 0, "sierra": 0, "aclimatación": 0, "base": 1, "sqlite": 1, "postgres": 1,
            "datos": 1, "voz": 2, "audio": 2}


def fake_embed(texts, hermes_home=None, timeout=60.0):
    vectors_out = []
    for text in texts:
        v = [0.0] * 8
        for word in text.lower().replace(".", " ").replace(":", " ").split():
            if word in CONCEPTS:
                v[CONCEPTS[word]] += 1.0
        v[3 + int(hashlib.sha256(text.encode()).hexdigest(), 16) % 5] += 0.05  # ruido
        vectors_out.append(v)
    return {"model": "fake-embed", "dim": 8, "vectors": vectors_out}


class VectorsTest(TempHomeTest):
    def setUp(self):
        super().setUp()
        embeddings.save_config({"embedding_backend": "ollama", "embedding_model": "fake-embed"}, str(self.home))
        self.store = open_for_home(self.home)
        conn = self.store.conn
        now = "2026-10-05T00:00:00Z"
        for tid, title in (("th_1", "Viaje a Huaraz y aclimatación"), ("th_2", "Base de datos: SQLite o Postgres"),
                           ("th_3", "Síntesis de voz y audio")):
            conn.execute("INSERT INTO threads (thread_id, title, status, agent_id, source_event_ids, created_by, created_at) "
                         "VALUES (?, ?, 'ACTIVE', ?, '[]', 'test', ?)", (tid, title, self.store.agent_id, now))

    def tearDown(self):
        self.store.close()
        super().tearDown()

    def test_semantic_neighbor_wins_without_shared_words(self):
        with mock.patch.object(embeddings, "embed", fake_embed):
            written = vectors.embed_owners(self.store.conn, [["thread", "th_1"], ["thread", "th_2"], ["thread", "th_3"]],
                                           str(self.home))
            self.assertEqual(written, 3)
            query = vectors.embed_query("la sierra y la montaña", str(self.home))
        hits = vectors.search(self.store.conn, "k", query, model="fake-embed", k=3)
        self.assertEqual(hits[0][1], "th_1")

    def test_unchanged_text_is_not_embedded_twice(self):
        with mock.patch.object(embeddings, "embed", fake_embed):
            vectors.embed_owners(self.store.conn, [["thread", "th_2"]], str(self.home))
            self.assertEqual(vectors.embed_owners(self.store.conn, [["thread", "th_2"]], str(self.home)), 0)
            self.store.conn.execute("UPDATE threads SET summary = 'ahora con otro resumen' WHERE thread_id = 'th_2'")
            self.assertEqual(vectors.embed_owners(self.store.conn, [["thread", "th_2"]], str(self.home)), 1)

    def test_index_refreshes_when_vectors_change(self):
        with mock.patch.object(embeddings, "embed", fake_embed):
            vectors.embed_owners(self.store.conn, [["thread", "th_3"]], str(self.home))
            q = vectors.embed_query("voz", str(self.home))
            self.assertEqual(len(vectors.search(self.store.conn, "k2", q, model="fake-embed")), 1)
            vectors.embed_owners(self.store.conn, [["thread", "th_1"]], str(self.home))
            self.assertEqual(len(vectors.search(self.store.conn, "k2", q, model="fake-embed")), 2)
