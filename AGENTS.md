# hermes-cognitive — guía para agentes

Instrucciones para cualquier agente (Claude Code, Codex, el propio Hermes) que trabaje en este repo.
Diseño: *Arquitectura de Entidad Cognitiva Persistente sobre Hermes Agent*. Plan por fases:
*Plan de Implementación — Entidad Cognitiva sobre Hermes* (ambos en `~/Downloads`). Ante una duda de
diseño, la pregunta que decide es la del §78: ¿esto ayuda a que la entidad acumule una historia, la
entienda, evolucione con ella y siga siendo la misma tras años y cambios de modelo?

Estado: F0 y F1 completas. Lo siguiente es F2 (reconsolidación, creencias, memoria prospectiva…).

## Qué es y dónde va cada cosa

Un plugin externo de Hermes Agent (`~/.hermes/hermes-agent`). **Nunca se modifica Hermes**: si falta
un enganche, se propone upstream; no se parchea el core.

```
plugins/cognitive/         memory provider (memory.provider: cognitive). Puerta delgada.
plugins/cognitive-hooks/   plugin general: tareas auxiliares, ctx.llm, hook post_api_request, `hermes cog`
src/hermes_cognitive/      toda la lógica (independiente de Hermes salvo provider.py y llm.py)
  ledger.py identity.py    F0: experiencia inmutable + identidad
  perception.py salience.py boundaries.py   anotación por turno, sin LLM
  processor.py             la única llamada LLM por tramo (tarea cognitive_processor)
  consolidation.py         salida del procesador → memoria, en una transacción
  threads.py graph.py fts.py vectors.py retrieval.py   memoria y recuperación
  jobs.py worker.py        cola durable y trabajo de fondo
  provider.py tools.py     integración con Hermes (prefetch, cog_recall, cog_threads)
  storage/migrations/      NNNN_nombre.sql, se aplican solas en orden
bench/                     vida sintética, oráculo, arnés; llm_sample.py mide el LLM real
tests/                     unittest; corren con el Python de Hermes
scripts/                   install.sh, test.sh, bench.sh, smoke.sh
```

Son **dos** plugins por obligación: Hermes nunca carga un memory provider como plugin general, y
registrar tareas auxiliares, usar `ctx.llm` y agregar comandos necesita el `ctx` completo. Comparten
`src/` porque los plugins se instalan como symlinks y su `__init__.py` resuelve el repo.

## Invariantes (no se negocian)

1. **El ledger es inmutable.** `events` y `blobs` son append-only (triggers) y encadenados por
   sha256. Nunca UPDATE/DELETE sobre ellos, nunca "arreglar" un evento. Si una interpretación estaba
   mal, se reprocesa desde la fuente (`hermes cog reprocess`) y lo viejo queda `superseded`.
2. **Procedencia obligatoria.** Toda fila derivada se escribe con `provenance.insert_derived`:
   `agent_id`, `source_event_ids` (eventos que existen), `created_by`, `created_at`, y si lo
   interpretó un LLM (`created_by` empieza con `llm:`), `model` y `provider`.
3. **Todo LLM pasa por el selector de Hermes.** Solo `hermes_cognitive.llm` habla con un modelo, vía
   `ctx.llm` con una tarea registrada en `tasks.py`. Prohibido importar SDKs de proveedores, elegir
   modelo/proveedor en el código o leer llaves. `tests/test_no_shortcuts.py` lo hace cumplir. La única
   excepción son los embeddings (Ollama local), porque `ctx.llm` no los ofrece.
4. **El caché de prompts de Hermes es sagrado.** Lo recuperado viaja en el mensaje de usuario
   (`prefetch`), nunca en el system prompt. `system_prompt_block` queda para la identidad (F3) y
   es estático durante toda la sesión.
5. **Nada se borra de la memoria.** Cambios de estado con historia (`thread_status_history`),
   creencias que se reemplazan sin perder la anterior (F2). Olvidar = bajar accesibilidad, no borrar.
6. **El usuario y la entidad son distintos.** Cada item tiene `holder` (`user`, `self`, `world`,
   `person:X`). Lo que piensa Jorge nunca se guarda como `self`.
7. **El costo por turno no crece con la historia.** El fast path es una llamada al modelo
   principal; el procesador corre por tramo (objetivo ≤ 1 llamada por turno no trivial, hoy ~0,45).
   Toda consulta está acotada (`GRAPH_EXPANSION`, `THREAD_EXPANSION`, prefiltro de candidatos).

## Reglas de integración con Hermes

- Rutas siempre desde el `hermes_home` recibido (`paths.py`); nunca `~/.hermes` fijo (perfiles).
- Hilos de fondo con `spawn_context_thread` (provider) para conservar el scope del perfil.
- Solo se escribe en `agent_context == "primary"`: subagentes, cron y flush no escriben.
- Solo superficies documentadas: `MemoryProvider`, `ctx.register_auxiliary_task`, `ctx.llm`,
  `ctx.register_hook`, `ctx.register_cli_command`. Las rutas internas de Hermes no son API.
- Datos en `$HERMES_HOME/plugin-data/cognitive/` (entra en `hermes backup`).
- Dependencias Python declaradas en `plugins/cognitive-hooks/pyproject.toml`, con cota superior;
  las admite el PM de Hermes al habilitar el plugin. Nunca `pip install` directo.

## Trampas conocidas (cada una costó un bug)

- El `__init__.py` de `cognitive-hooks` **no puede mencionar** `MemoryProvider`,
  `register_memory_provider`, `CronScheduler` ni `register_cron_scheduler` en sus primeros 8192
  caracteres: Hermes lo clasificaría como plugin exclusivo y no lo cargaría.
- Hermes no pasa el modelo al provider. El modelo real de cada turno sale del hook
  `post_api_request` (`runtime.py`).
- `sync_turn` corre en un hilo de fondo de Hermes: el turno N+1 puede empezar antes de que se
  sincronice el N. Los metadatos de turno se guardan por mensaje, no en una variable única.
- Un `hermes -z` vive segundos: puede morir a mitad de una llamada LLM. Por eso la cola tiene lease
  corto con heartbeat y la consolidación descarta tramos que ya procesó otro proceso (`StaleInput`).
- Una llamada por `ctx.llm` puede quedarse colgada aunque Hermes tenga timeout. `llm.py` corta por
  tiempo real (2× el timeout de la tarea) y el trabajo vuelve a la cola.
- En el FTS, borrar por `owner_id` recorre toda la tabla: se usa `fts_docs` (owner → rowid).
- Las cron de Hermes corren con `skip_memory=True`: un trabajo cognitivo desde cron debe abrir el
  almacén directamente, no esperar al provider.
- Los tiempos de la historia son `occurred_at` (cuándo pasó), no `ts` del ledger (cuándo se
  registró). El mantenimiento de threads recibe el "ahora" de la vida, no del reloj, en el benchmark.

## Cómo trabajar

```bash
scripts/test.sh                                  # siempre antes de commitear; HERMES_HOME temporal
scripts/bench.sh --system oracle --episodes 1500 --years 1   # rápido (~1 min)
scripts/bench.sh --system oracle --episodes 10000            # vida de 3 años (~8 min)
scripts/smoke.sh cognitivo-dev                   # después de cada `hermes update`
hermes -p cognitivo-dev cog status | context | recall | threads | episodes | show <id>
hermes -p cognitivo-dev cog bench-llm --sessions 3           # calidad del LLM real (gasta llamadas)
```

- Las pruebas **nunca** llaman a un LLM ni a Ollama: usan fachadas falsas (`ScriptedLlm`,
  `fake_embed`) y `embedding_backend: off`. Heredan de `TempHomeTest`; nunca tocan `~/.hermes`.
- Se prueba el contrato, no una foto: relaciones entre datos e invariantes, no conteos fijos.
- Desarrollo en el perfil `cognitivo-dev`; el perfil principal de Jorge no se toca sin su permiso.
- Gastar llamadas reales (luna), descargar modelos, crear servicios o subir a GitHub: preguntar antes.

## Cómo extender

- **Tabla o columna nueva**: migración nueva `storage/migrations/NNNN_nombre.sql`; nunca editar
  una migración ya aplicada. Si es conocimiento derivado, con las columnas de procedencia.
- **Tarea LLM nueva**: agregarla a `tasks.py` (aparece sola en `hermes model`) y llamarla con
  `llm.complete_structured(task=...)`. Con defaults de `reasoning_effort` y `timeout`.
- **Tipo de item o relación nueva**: `ITEM_TYPES` / `RELATIONS` en `processor.py`, su esquema JSON
  y las instrucciones del procesador; `normalize` descarta lo que no reconoce.
- **Herramienta para el modelo**: solo si de verdad hace falta (cada una viaja en cada llamada).
  Hoy son dos: `cog_recall` y `cog_threads`.
- **Fase nueva**: cada fase tiene criterio de salida en el plan; no se empieza la siguiente sin
  cumplirlo, y los números del benchmark se anotan en el plan.

## Estilo

- Código y comentarios en español; los comentarios dicen *por qué*, no *qué*.
- Módulos chicos por tema. Si uno pasa de ~600 líneas, se parte antes de agregarle cosas.
- Commits pequeños, con lo que cambió y por qué; `scripts/test.sh` en verde antes de cada uno.
