"""Calidad del procesador real (F1.14): luna sobre unas pocas sesiones sintéticas con verdad conocida.

Se corre con ``hermes -p <perfil> cog bench-llm`` para que el LLM salga por ``ctx.llm`` y la tarea
``cognitive_processor``, igual que en producción. Mide:

- segmentación: F1 de las fronteras entre episodios (turnos consecutivos de episodios distintos)
- threads: pureza (cada thread predicho, ¿de cuántos threads reales mezcla?) y fragmentación
  (cada thread real, ¿en cuántos threads predichos quedó partido?), entre sesiones distintas
- extracción: recall de decisiones, pendientes y preferencias (¿hay un item de ese tipo con ese
  turno como evidencia?)
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))

from generator import generate  # noqa: E402

from hermes_cognitive import embeddings, perception, worker  # noqa: E402
from hermes_cognitive.store import open_for_home  # noqa: E402

KIND_FOR_TAG = {"decision": ("decision", "conclusion"), "open_loop": ("unresolved", "question"),
                "preference": ("preference",)}


def run(sessions: int = 6, seed: int = 3) -> dict:
    with tempfile.TemporaryDirectory(prefix="cog-llm-") as tmp:
        life = Path(tmp) / "life"
        generate(life, seed=seed, episodes=260, years=0.5)
        timeline = [json.loads(line) for line in (life / "timeline.jsonl").read_text(encoding="utf-8").splitlines()]
        # Sesiones con varios episodios y threads repetidos entre ellas: lo que hay que reconstruir.
        chosen = [s for s in timeline if len(s["turns"]) >= 4][:sessions]
        home = Path(tmp) / ".hermes"
        home.mkdir()
        embeddings.save_config({"embedding_backend": "off"}, str(home))
        store = open_for_home(home)
        event_turn = {}
        for session in chosen:
            for turn in session["turns"]:
                row = store.ledger.append("bench", "turn", {"user": turn["user"], "assistant": turn["assistant"],
                                                            "occurred_at": turn["ts"]}, session_id=session["session_id"])
                event = store.conn.execute("SELECT * FROM events WHERE seq = ?", (row["seq"],)).fetchone()
                perception.annotate(store.conn, event)
                event_turn[row["event_id"]] = turn
        started = time.perf_counter()
        calls, failures = 0, []
        for session in chosen:
            try:
                calls += worker.process_session(store, session["session_id"], final=True)["llm_calls"]
            except Exception as exc:  # un timeout no invalida la medición del resto
                failures.append(f"{session['session_id']}: {exc.__class__.__name__}: {exc}")
            print(f"[bench-llm] {session['session_id']} listo ({time.perf_counter() - started:.0f}s)",
                  file=sys.stderr, flush=True)
        seconds = time.perf_counter() - started
        result = _score(store.conn, chosen, event_turn)
        result.update({"sessions": len(chosen), "turns": sum(len(s["turns"]) for s in chosen), "llm_calls": calls,
                       "seconds": round(seconds, 1), "failures": failures})
        store.close()
    return result


def _score(conn, sessions: list, event_turn: dict) -> dict:
    turn_episode, turn_thread = {}, {}
    for ep in conn.execute("SELECT episode_id, source_event_ids FROM episodes WHERE status != 'superseded'"):
        primary = conn.execute("SELECT thread_id FROM episode_threads WHERE episode_id = ? AND role = 'primary'",
                               (ep["episode_id"],)).fetchone()
        for event_id in json.loads(ep["source_event_ids"]):
            turn = event_turn.get(event_id)
            if turn:
                turn_episode[turn["turn_id"]] = ep["episode_id"]
                turn_thread[turn["turn_id"]] = primary["thread_id"] if primary else None

    def truth_episode(t):
        tags = t["tags"]
        return tags.get("episode") or f"aside:{tags.get('preference') or tags.get('person') or t['turn_id']}"

    tp = fp = fn = 0
    for s in sessions:
        for a, b in zip(s["turns"], s["turns"][1:]):
            truth = truth_episode(a) != truth_episode(b)
            pred = turn_episode.get(a["turn_id"]) != turn_episode.get(b["turn_id"])
            tp += truth and pred
            fp += pred and not truth
            fn += truth and not pred
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    by_pred, by_true = defaultdict(Counter), defaultdict(set)
    for s in sessions:
        for t in s["turns"]:
            gen_thread = t["tags"].get("thread")
            pred = turn_thread.get(t["turn_id"])
            if gen_thread and pred:
                by_pred[pred][gen_thread] += 1
                by_true[gen_thread].add(pred)
    purity = sum(c.most_common(1)[0][1] for c in by_pred.values()) / max(1, sum(sum(c.values()) for c in by_pred.values()))
    fragmentation = sum(len(v) for v in by_true.values()) / max(1, len(by_true))

    evidence = defaultdict(set)
    for item in conn.execute("SELECT type, source_event_ids FROM memory_items"):
        for event_id in json.loads(item["source_event_ids"]):
            if event_id in event_turn:
                evidence[item["type"]].add(event_turn[event_id]["turn_id"])
    extraction = {}
    for tag, kinds in KIND_FOR_TAG.items():
        wanted = [t["turn_id"] for s in sessions for t in s["turns"] if tag in t["tags"]]
        got = set().union(*(evidence[k] for k in kinds))
        extraction[tag] = {"n": len(wanted), "recall": round(sum(t in got for t in wanted) / len(wanted), 3) if wanted else None}

    return {"segmentation": {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)},
            "threads": {"predicted": len(by_pred), "true": len(by_true), "purity": round(purity, 3),
                        "fragmentation": round(fragmentation, 2)},
            "extraction": extraction}
