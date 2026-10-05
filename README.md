# hermes-cognitive

Entidad cognitiva persistente sobre [Hermes Agent](https://github.com/NousResearch/hermes-agent).
Diseño: *Arquitectura de Entidad Cognitiva Persistente sobre Hermes Agent*. Plan:
*Plan de Implementación — Entidad Cognitiva sobre Hermes* (ambos en `~/Downloads`).

Estado: **Fase 1 (MVP cognitivo)** — la entidad registra, organiza y recuerda.

## Qué hace hoy

1. Cada turno queda en el ledger inmutable y se anota sin LLM: *salience* (skip / light / deep)
   y probabilidad de fin de episodio, de sesión y de cambio de thread
2. Cuando termina un tramo (cambio de tema, varios turnos acumulados, fin de sesión), un trabajo
   de fondo hace **una** llamada por la tarea `cognitive_processor`: episodios, threads, items
   (decisiones, pendientes, preferencias…), entidades y relaciones
3. La consolidación lo guarda con procedencia, actualiza el grafo y el estado de los threads
   (ACTIVE → DORMANT → REOPENED), y encola los embeddings (`bge-m3`)
4. Antes de cada turno, `prefetch` busca (léxico + vectores + grafo) y entiende la intención:
   "¿dónde estábamos con X?" devuelve lo decidido y lo pendiente del thread
5. El modelo tiene `cog_recall` y `cog_threads` para buscar por su cuenta, también "como se
   sabía" en una fecha (`as_of`)

La cola es durable: si un `hermes -z` termina a mitad de un trabajo, el lease vence y otro proceso
lo retoma; la consolidación descarta resultados de turnos que ya procesó otro proceso.

## Cómo está armado

```
plugins/cognitive/        memory provider (memory.provider: cognitive) — captura al ledger
plugins/cognitive-hooks/  plugin general — tareas en el selector de modelos, ctx.llm, `hermes cog`
src/hermes_cognitive/     toda la lógica, independiente de Hermes
bench/                    vida sintética de años + arnés de evaluación (§61–§65)
tests/                    unitarias, invariantes y E2E contra el MemoryManager real
scripts/                  install, test, bench, smoke
```

Son dos plugins porque Hermes nunca carga un memory provider como plugin general, y registrar
tareas auxiliares, usar `ctx.llm` y agregar comandos necesita el `ctx` completo. Ambos comparten
`src/hermes_cognitive` (se instalan como symlinks; el `__init__.py` resuelve el repo).

Reglas que no se negocian:

- **Ledger inmutable**: cada turno, cambio de memoria builtin y resultado de subagente queda en
  `events`, append-only (triggers) y encadenado por sha256. `hermes cog ledger verify` lo
  comprueba entero. Lo grande va a `blobs` direccionado por hash
- **Todo LLM pasa por el selector de Hermes** (A9): `hermes_cognitive.llm` usa `ctx.llm` con
  una tarea registrada. Cambiar el modelo de una función cognitiva = `hermes model` → modelos
  auxiliares. `tests/test_no_shortcuts.py` falla si alguien importa un SDK o lee una llave
- **Procedencia obligatoria**: lo derivado se escribe con `provenance.insert_derived`, que
  rechaza filas sin fuente en el ledger
- **Embeddings locales** (`bge-m3` vía Ollama), la única pieza fuera del selector porque
  `ctx.llm` no hace embeddings

Datos: `$HERMES_HOME/plugin-data/cognitive/cognitive.db` (entra en `hermes backup`).

## Uso

```bash
scripts/install.sh cognitivo-dev          # symlinks + plugins.enabled + memory.provider
scripts/test.sh                           # pruebas con el Python de Hermes, HERMES_HOME temporal
scripts/smoke.sh cognitivo-dev            # después de cada `hermes update`
scripts/smoke.sh cognitivo-dev --with-turn  # además un turno real y una llamada por el selector
scripts/bench.sh --episodes 10000         # benchmark longitudinal

hermes -p cognitivo-dev cog status
hermes -p cognitivo-dev cog ledger verify
hermes -p cognitivo-dev cog ledger tail -n 20
hermes -p cognitivo-dev cog import --source ~/.hermes/state.db
hermes -p cognitivo-dev cog llm-test --task cognitive_processor
hermes -p cognitivo-dev cog embeddings

hermes -p cognitivo-dev cog process [--backfill] [--embed-all]   # drena la cola ahora
hermes -p cognitivo-dev cog threads
hermes -p cognitivo-dev cog episodes -n 10
hermes -p cognitivo-dev cog show <id>                           # con su evidencia en el ledger
hermes -p cognitivo-dev cog context "¿Dónde estábamos con X?"   # lo que inyectaría el prefetch
hermes -p cognitivo-dev cog recall "qué decidimos sobre Y" --as-of 2026-12-01
hermes -p cognitivo-dev cog reprocess <session_id>

scripts/bench.sh --system oracle --episodes 10000   # extractor perfecto + recuperación real
```

## Tareas en el selector de modelos

| Tarea | Para qué | Fase |
|---|---|---|
| `cognitive_processor` | episodios, threads, decisiones, open loops por turno | F1 |
| `cognitive_rerank` | reranking e intención en recuperaciones profundas | F1 |
| `cognitive_judge` | contradicciones, reconsolidación, atención | F2 |
| `cognitive_reflection` | reflexión jerárquica, narrativa, self model | F2 |
| `cognitive_continuity` | suite de continuidad para migraciones | F3 |

Todas empiezan en `auto` (modelo principal).
