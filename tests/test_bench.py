"""El benchmark es reproducible y toda pregunta cita turnos que existen."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from helpers import REPO

sys.path.insert(0, str(REPO / "bench"))
from generator import generate  # noqa: E402


class BenchGeneratorTest(unittest.TestCase):
    def _life(self, seed):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        return out, generate(out, seed=seed, episodes=400, years=1)

    def test_same_seed_same_life(self):
        (out_a, stats_a), (out_b, stats_b) = self._life(3), self._life(3)
        self.assertEqual(stats_a, stats_b)
        self.assertEqual((out_a / "timeline.jsonl").read_text(), (out_b / "timeline.jsonl").read_text())

    def test_questions_cite_existing_turns_and_time_is_ordered(self):
        out, _ = self._life(5)
        turn_ids, last_ts = set(), ""
        for line in (out / "timeline.jsonl").read_text().splitlines():
            for turn in json.loads(line)["turns"]:
                turn_ids.add(turn["turn_id"])
                self.assertGreaterEqual(turn["ts"], last_ts[:10])
                last_ts = turn["ts"]
        for line in (out / "questions.jsonl").read_text().splitlines():
            question = json.loads(line)
            self.assertTrue(set(question.get("evidence", [])) <= turn_ids, question)

    def test_seeds_the_phenomena_the_plan_requires(self):
        _, stats = self._life(11)
        for key in ("reopenings", "contradictions", "preference_changes", "false_memories", "open_loops_left"):
            self.assertGreater(stats[key], 0, key)
