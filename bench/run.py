"""Arnés del benchmark (§61–§65).

Ingiere la vida sintética en un ledger temporal, en orden cronológico, y mide:

- Ingesta (F0): completitud, integridad de la cadena, trazabilidad de la evidencia, velocidad
- Memoria (F1): con ``--system oracle`` cada sesión pasa por la consolidación real con un extractor
  perfecto (``oracle.py``) y las preguntas se responden con la recuperación real, puntuadas por tipo
- Recuperación (F1): recall@10 de la evidencia de cada pregunta con ``Retriever.search`` sobre el
  texto de la pregunta (lo que de verdad prueba la búsqueda híbrida), acierto de thread y latencia
- ``--embeddings``: suma bge-m3 (Ollama) a la búsqueda; sin la opción, solo léxica + grafo

Uso: ``scripts/bench.sh --system oracle --episodes 2000 [--embeddings]``
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional, Protocol

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hermes_cognitive import embeddings, perception, vectors  # noqa: E402
from hermes_cognitive.retrieval import Retriever  # noqa: E402
from hermes_cognitive.store import open_for_home  # noqa: E402

from generator import generate  # noqa: E402
from oracle import MemorySystem, OracleProcessor  # noqa: E402


def log(msg: str) -> None:
    print(f"[bench {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


class System(Protocol):
    name: str

    def answer(self, question: dict, as_of: str) -> Optional[Any]: ...


class NullSystem:
    name = "null (sin memoria)"

    def answer(self, question: dict, as_of: str) -> Optional[Any]:
        return None


def score(question: dict, answer: Any) -> float:
    if answer is None:
        return 0.0
    expected = question["expected"]
    if "must_not" in question and str(question["must_not"]) == str(answer):
        return 0.0
    if isinstance(expected, list):
        got = list(answer) if isinstance(answer, (list, set, tuple)) else [answer]
        if question["type"] == "opinion_change":
            return 1.0 if got == expected else 0.0  # el orden importa: es una historia
        got_set, exp_set = set(got), set(expected)
        if not exp_set:
            return 1.0 if not got_set else 0.0
        hits = len(got_set & exp_set)
        if not hits:
            return 0.0
        precision, recall = hits / len(got_set), hits / len(exp_set)
        return 2 * precision * recall / (precision + recall)
    return 1.0 if str(expected) == str(answer) else 0.0


def ingest(life_dir: Path, store) -> dict:
    turn_by_seq, event_turn, sessions = {}, {}, []
    started = time.perf_counter()
    with (life_dir / "timeline.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            session = json.loads(line)
            sessions.append(session["session_id"])
            for turn in session["turns"]:
                row = store.ledger.append("bench", "turn", {
                    "user": turn["user"], "assistant": turn["assistant"], "occurred_at": turn["ts"],
                    "bench_turn_id": turn["turn_id"],
                }, session_id=session["session_id"])
                event = store.conn.execute("SELECT * FROM events WHERE seq = ?", (row["seq"],)).fetchone()
                perception.annotate(store.conn, event)
                turn_by_seq[row["seq"]] = turn
                event_turn[row["event_id"]] = turn["turn_id"]
    elapsed = time.perf_counter() - started
    verified = store.ledger.verify()
    return {"turns": len(turn_by_seq), "seconds": round(elapsed, 2), "chain_ok": verified.ok,
            "_turn_by_seq": turn_by_seq, "_event_turn": event_turn, "_sessions": sessions}


def evaluate(questions: list, system: System) -> dict:
    by_type: dict = defaultdict(list)
    for q in questions:
        by_type[q["type"]].append(score(q, system.answer(q, q["as_of"])))
    return {
        "system": system.name,
        "by_type": {k: {"n": len(v), "score": round(sum(v) / len(v), 3)} for k, v in sorted(by_type.items())},
        "overall": round(sum(sum(v) for v in by_type.values()) / max(1, len(questions)), 3),
    }


CONTENT_TYPES = ("false_memory", "opinion_change", "time_travel", "pending")


def retrieval_recall(questions: list, retriever: Retriever, event_turn: dict, k: int = 10) -> dict:
    found: dict = defaultdict(list)
    latencies = []
    for q in questions:
        if not q.get("evidence") or q["type"] == "prospective":
            continue
        t0 = time.perf_counter()
        hits = retriever.search(q["question"], as_of=q["as_of"], k=k)
        latencies.append((time.perf_counter() - t0) * 1000)
        turns = {event_turn.get(e) for h in hits for e in json.loads(h.row["source_event_ids"])}
        found[q["type"]].append(1.0 if turns & set(q["evidence"]) else 0.0)
    flat = [x for v in found.values() for x in v]
    # Las preguntas con contenido propio son las que prueban la búsqueda; las de estructura
    # ("¿qué decisiones dependen de esta?") se responden por el grafo y el estado del thread.
    content = [x for t in CONTENT_TYPES for x in found.get(t, [])]
    return {"k": k, "recall": round(sum(flat) / max(1, len(flat)), 3),
            "recall_content_questions": round(sum(content) / max(1, len(content)), 3),
            "by_type": {t: round(sum(v) / len(v), 3) for t, v in sorted(found.items())},
            "latency_ms_p50": round(statistics.median(latencies), 1) if latencies else None,
            "latency_ms_p95": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1) if latencies else None}


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark longitudinal de la entidad cognitiva")
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--years", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--system", choices=["null", "oracle"], default="oracle")
    parser.add_argument("--embeddings", action="store_true", help="Usar bge-m3 vía Ollama en la búsqueda")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    args = parser.parse_args()

    life_dir = args.out / f"life-s{args.seed}-e{args.episodes}"
    stats = generate(life_dir, seed=args.seed, episodes=args.episodes, years=args.years)
    truth = json.loads((life_dir / "truth.json").read_text(encoding="utf-8"))
    questions = [json.loads(line) for line in (life_dir / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    results: dict = {"stats": stats, "system": args.system, "embeddings": args.embeddings}

    with tempfile.TemporaryDirectory(prefix="cog-bench-") as tmp:
        home = Path(tmp) / ".hermes"
        home.mkdir()
        embeddings.save_config({"embedding_backend": "ollama" if args.embeddings else "off"}, str(home))
        store = open_for_home(home)
        log(f"ingesta de {stats['turns']} turnos")
        ingestion = ingest(life_dir, store)
        turn_by_seq, event_turn, sessions = (ingestion.pop("_turn_by_seq"), ingestion.pop("_event_turn"),
                                             ingestion.pop("_sessions"))
        known_turns = set(event_turn.values())
        untraceable = sum(1 for q in questions for t in q.get("evidence", []) if t not in known_turns)
        results["ingestion"] = {**ingestion, "evidence_untraceable": untraceable}

        if args.system == "null":
            results["evaluation"] = evaluate(questions, NullSystem())
        else:
            oracle = OracleProcessor(store.conn, store.agent_id, truth)
            oracle.seq_turn = turn_by_seq
            log("consolidación con el oráculo")
            t0 = time.perf_counter()
            batches = sum(oracle.process_session(sid) for sid in dict.fromkeys(sessions))
            results["processing"] = {"batches": batches, "seconds": round(time.perf_counter() - t0, 1),
                                     **{name: store.conn.execute(sql).fetchone()[0] for name, sql in (
                                         ("threads", "SELECT COUNT(*) FROM threads"),
                                         ("episodes", "SELECT COUNT(*) FROM episodes"),
                                         ("items", "SELECT COUNT(*) FROM memory_items"),
                                         ("edges", "SELECT COUNT(*) FROM edges"),
                                         ("reopened", "SELECT COUNT(*) FROM thread_status_history WHERE to_status = 'REOPENED'"))}}
            if args.embeddings:
                t0 = time.perf_counter()
                owners = [list(r) for r in store.conn.execute(
                    "SELECT 'thread', thread_id FROM threads UNION ALL SELECT 'episode', episode_id FROM episodes "
                    "UNION ALL SELECT 'item', item_id FROM memory_items")]
                store.conn.execute("BEGIN")
                written = vectors.embed_owners(store.conn, owners, str(home))
                store.conn.execute("COMMIT")
                results["processing"]["embedded"] = written
                results["processing"]["embed_seconds"] = round(time.perf_counter() - t0, 1)
            retriever = Retriever(store.conn, db_key=str(store.path), hermes_home=str(home), use_vectors=args.embeddings)
            log("evaluación de preguntas")
            system = MemorySystem(store.conn, retriever, event_turn, truth, oracle.thread_map)
            t0 = time.perf_counter()
            results["evaluation"] = evaluate(questions, system)
            results["evaluation"]["seconds"] = round(time.perf_counter() - t0, 1)
            results["evaluation"]["thread_match_accuracy"] = round(system.thread_hits / max(1, system.thread_total), 3)
            log("recall de recuperación")
            results["retrieval"] = retrieval_recall(questions, retriever, event_turn)
        store.close()

    results["question_types"] = dict(Counter(q["type"] for q in questions))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"results-{stamp}.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=1, ensure_ascii=False))
    ok = results["ingestion"]["chain_ok"] and results["ingestion"]["evidence_untraceable"] == 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
