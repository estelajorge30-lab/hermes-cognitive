"""Salience gate y boundary detector: baratos, deterministas, en español."""

import unittest

import helpers  # noqa: F401

from hermes_cognitive import boundaries, salience


class SalienceTest(unittest.TestCase):
    def test_trivial_messages_are_skipped(self):
        for text in ("ok", "Gracias!", "exacto", "dale 👍", "jajaja", "/model", "", "  vale.  "):
            with self.subTest(text=text):
                self.assertEqual(salience.assess(text).level, "skip")

    def test_memorable_messages_go_deep(self):
        cases = {
            "Decidimos usar SQLite para el MVP": "decision",
            "Queda pendiente definir el decay": "pending",
            "Recuérdame preguntarle a Pedro por los resultados": "commitment",
            "Prefiero respuestas cortas en listas": "preference",
            "¿Dónde estábamos con la arquitectura de memoria?": "status",
        }
        for text, reason in cases.items():
            with self.subTest(text=text):
                result = salience.assess(text)
                self.assertEqual(result.level, "deep")
                self.assertIn(reason, result.reasons)

    def test_normal_conversation_is_light(self):
        self.assertEqual(salience.assess("¿Cómo se configura el gateway de Telegram?").level, "light")


class BoundaryTest(unittest.TestCase):
    def test_farewell_closes_the_session(self):
        b = boundaries.assess("Gracias, mañana seguimos")
        self.assertGreater(b.p_end_session, 0.6)
        self.assertIn("farewell", b.signals)

    def test_topic_shift_changes_thread_but_not_session(self):
        b = boundaries.assess("Ahora otra cosa: ¿cuánto cuesta la API?")
        self.assertGreater(b.p_thread_change, 0.6)
        self.assertLess(b.p_end_session, 0.5)

    def test_follow_up_keeps_everything_together(self):
        b = boundaries.assess("y entonces cómo lo guardamos?")
        self.assertLess(b.p_end_episode, 0.2)
        self.assertLess(b.p_thread_change, 0.2)

    def test_long_gap_and_day_change_are_signals(self):
        b = boundaries.assess("hola de nuevo", occurred_at="2026-10-06T09:00:00Z", previous_at="2026-10-05T18:00:00Z")
        self.assertTrue({"long_inactivity", "day_change"} <= set(b.signals))

    def test_open_loops_hold_the_episode_open(self):
        closed = boundaries.assess("listo, ya quedó")
        held = boundaries.assess("listo, ya quedó", open_loops=3)
        self.assertLess(held.p_end_episode, closed.p_end_episode)
