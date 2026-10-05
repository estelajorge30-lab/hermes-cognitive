"""Arnés del benchmark (§61–§65).

Ingiere la vida sintética en un ledger temporal, en orden cronológico, y mide:

- F0 (ya activo): completitud de ingesta, integridad de la cadena, trazabilidad de la evidencia
  (cada turno citado por una pregunta existe como evento del ledger) y velocidad de ingesta
- F1+ (preparado): un ``System`` responde cada pregunta "como si fuera" ``as_of``; se puntúa por
  tipo. En F0 el sistema es ``NullSystem`` y la línea base es 0: el arnés funciona antes que la
  memoria, como pide el plan

Uso: ``scripts/bench.sh [--episodes 2000]``
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional, Protocol

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hermes_cognitive.store import open_for_home  # noqa: E402

from generator import generate  # noqa: E402


class System(Protocol):
    name: str

    def answer(self, question: dict, as_of: str) -> Optional[Any]: ...


class NullSystem:
    name = "null (F0: sin memoria todavía)"

    def answer(self, question: dict, as_of: str) -> Optional[Any]:
        return None


def score(question: dict, answer: Any) -> float:
    if answer is None:
        return 0.0
    expected = question["expected"]
    if "must_not" in question and str(question["must_not"]) in str(answer):
        return 0.0
    if isinstance(expected, list):
        got = set(answer) if isinstance(answer, (list, set, tuple)) else {answer}
        if not expected:
            return 1.0 if not got else 0.0
        hits = len(got & set(expected))
        precision = hits / len(got) if got else 0.0
        recall = hits / len(expected)
        return 0.0 if hits == 0 else 2 * precision * recall / (precision + recall)
    return 1.0 if str(expected) in str(answer) else 0.0


def ingest(life_dir: Path, home: Path) -> dict:
    store = open_for_home(home)
    turn_to_event: dict = {}
    started = time.perf_counter()
    turns = 0
    with (life_dir / "timeline.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            session = json.loads(line)
            for turn in session["turns"]:
                row = store.ledger.append("bench", "turn", {
                    "user": turn["user"], "assistant": turn["assistant"], "occurred_at": turn["ts"],
                    "bench_turn_id": turn["turn_id"],
                }, session_id=session["session_id"])
                turn_to_event[turn["turn_id"]] = row["event_id"]
                turns += 1
    elapsed = time.perf_counter() - started
    verified = store.ledger.verify()
    store.close()
    return {"turns_in_timeline": turns, "events_written": len(turn_to_event), "seconds": round(elapsed, 2),
            "turns_per_second": round(turns / elapsed) if elapsed else None,
            "chain_ok": verified.ok, "chain_reason": verified.reason, "turn_to_event": turn_to_event}


def evaluate(life_dir: Path, system: System, turn_to_event: dict) -> dict:
    by_type: dict = defaultdict(list)
    untraceable = 0
    with (life_dir / "questions.jsonl").open(encoding="utf-8") as fh:
        questions = [json.loads(line) for line in fh]
    for q in questions:
        untraceable += sum(1 for t in q.get("evidence", []) if t not in turn_to_event)
        by_type[q["type"]].append(score(q, system.answer(q, q["as_of"])))
    return {
        "system": system.name,
        "questions": len(questions),
        "by_type": {k: {"n": len(v), "score": round(sum(v) / len(v), 3)} for k, v in sorted(by_type.items())},
        "overall": round(sum(sum(v) for v in by_type.values()) / max(1, len(questions)), 3),
        "evidence_untraceable": untraceable,
        "question_types": dict(Counter(q["type"] for q in questions)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark longitudinal de la entidad cognitiva")
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--years", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    args = parser.parse_args()

    life_dir = args.out / f"life-s{args.seed}-e{args.episodes}"
    stats = generate(life_dir, seed=args.seed, episodes=args.episodes, years=args.years)
    with tempfile.TemporaryDirectory(prefix="cog-bench-") as tmp:
        home = Path(tmp) / ".hermes"
        home.mkdir()
        ingestion = ingest(life_dir, home)
    turn_to_event = ingestion.pop("turn_to_event")
    results = {"stats": stats, "ingestion": ingestion, "evaluation": evaluate(life_dir, NullSystem(), turn_to_event)}
    results["f0_pass"] = (ingestion["chain_ok"] and ingestion["events_written"] == ingestion["turns_in_timeline"]
                          and results["evaluation"]["evidence_untraceable"] == 0)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (args.out / f"results-{stamp}.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=1, ensure_ascii=False))
    return 0 if results["f0_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
