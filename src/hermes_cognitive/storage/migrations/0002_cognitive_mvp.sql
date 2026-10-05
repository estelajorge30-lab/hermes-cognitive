-- F1: anotaciones por turno, cola de trabajo, threads, episodios, memoria, entidades, grafo,
-- embeddings e índice de texto. Todo lo derivado lleva procedencia (A5): agent_id,
-- source_event_ids, created_by, created_at y, si lo interpretó un LLM, model y provider.

-- Salience gate + boundary detector, uno por evento de turno (cálculo barato, sin LLM).
CREATE TABLE turn_annotations (
    event_id        TEXT PRIMARY KEY REFERENCES events(event_id),
    seq             INTEGER NOT NULL,
    session_id      TEXT,
    occurred_at     TEXT NOT NULL,
    salience        TEXT NOT NULL,
    salience_reasons TEXT,
    p_end_episode   REAL,
    p_end_session   REAL,
    p_thread_change REAL,
    boundary_signals TEXT,
    processed_at    TEXT,
    processed_by    TEXT,
    created_at      TEXT NOT NULL
);
CREATE INDEX turn_annotations_pending ON turn_annotations(session_id, processed_at, seq);

-- Cola durable: un proceso que termina (hermes -z) no pierde trabajo; lo retoma el siguiente,
-- `hermes cog process` o un cron.
CREATE TABLE cog_jobs (
    id          INTEGER PRIMARY KEY,
    kind        TEXT NOT NULL,
    dedupe_key  TEXT,
    payload     TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'pending',
    attempts    INTEGER NOT NULL DEFAULT 0,
    last_error  TEXT,
    lease_until TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX cog_jobs_status ON cog_jobs(status, id);
CREATE UNIQUE INDEX cog_jobs_dedupe ON cog_jobs(dedupe_key) WHERE status IN ('pending', 'running');

CREATE TABLE threads (
    thread_id        TEXT PRIMARY KEY,
    title            TEXT NOT NULL,
    summary          TEXT,
    status           TEXT NOT NULL,
    merged_into      TEXT REFERENCES threads(thread_id),
    first_active_at  TEXT,
    last_active_at   TEXT,
    episode_count    INTEGER NOT NULL DEFAULT 0,
    agent_id         TEXT NOT NULL,
    source_event_ids TEXT NOT NULL,
    created_by       TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    model            TEXT,
    provider         TEXT,
    updated_at       TEXT
);
CREATE INDEX threads_status ON threads(status, last_active_at);

CREATE TABLE thread_status_history (
    id               INTEGER PRIMARY KEY,
    thread_id        TEXT NOT NULL REFERENCES threads(thread_id),
    from_status      TEXT,
    to_status        TEXT NOT NULL,
    reason           TEXT,
    at               TEXT NOT NULL,
    source_event_ids TEXT,
    created_by       TEXT NOT NULL
);

CREATE TABLE episodes (
    episode_id           TEXT PRIMARY KEY,
    session_id           TEXT,
    title                TEXT NOT NULL,
    summary              TEXT,
    status               TEXT NOT NULL,
    start_seq            INTEGER NOT NULL,
    end_seq              INTEGER NOT NULL,
    occurred_start       TEXT NOT NULL,
    occurred_end         TEXT NOT NULL,
    importance           REAL,
    confidence           REAL,
    segmentation_version INTEGER NOT NULL DEFAULT 1,
    superseded_by        TEXT,
    agent_id             TEXT NOT NULL,
    source_event_ids     TEXT NOT NULL,
    created_by           TEXT NOT NULL,
    created_at           TEXT NOT NULL,
    model                TEXT,
    provider             TEXT,
    updated_at           TEXT
);
CREATE INDEX episodes_session ON episodes(session_id, status);
CREATE INDEX episodes_time ON episodes(occurred_start);

CREATE TABLE episode_threads (
    episode_id TEXT NOT NULL REFERENCES episodes(episode_id),
    thread_id  TEXT NOT NULL REFERENCES threads(thread_id),
    role       TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (episode_id, thread_id)
);
CREATE INDEX episode_threads_thread ON episode_threads(thread_id);

-- Memoria episódica/semántica/procedural de F1. F2 agrega versionado de creencias encima.
CREATE TABLE memory_items (
    item_id          TEXT PRIMARY KEY,
    type             TEXT NOT NULL,
    content          TEXT NOT NULL,
    subject          TEXT,
    value            TEXT,
    holder           TEXT NOT NULL,
    confidence       REAL,
    importance       REAL,
    status           TEXT NOT NULL,
    episode_id       TEXT REFERENCES episodes(episode_id),
    thread_id        TEXT REFERENCES threads(thread_id),
    skill_ref        TEXT,
    occurred_at      TEXT NOT NULL,
    closed_at        TEXT,
    closed_by_event  TEXT,
    agent_id         TEXT NOT NULL,
    source_event_ids TEXT NOT NULL,
    created_by       TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    model            TEXT,
    provider         TEXT
);
CREATE INDEX memory_items_thread ON memory_items(thread_id, type, status);
CREATE INDEX memory_items_subject ON memory_items(subject, occurred_at);

CREATE TABLE entities (
    entity_id        TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    norm_name        TEXT NOT NULL,
    kind             TEXT NOT NULL,
    aliases          TEXT,
    first_seen_at    TEXT NOT NULL,
    last_seen_at     TEXT NOT NULL,
    mention_count    INTEGER NOT NULL DEFAULT 1,
    agent_id         TEXT NOT NULL,
    source_event_ids TEXT NOT NULL,
    created_by       TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    model            TEXT,
    provider         TEXT
);
CREATE UNIQUE INDEX entities_norm ON entities(norm_name, kind);

-- Grafo semántico temporal (§17, §59).
CREATE TABLE edges (
    edge_id          TEXT PRIMARY KEY,
    source_type      TEXT NOT NULL,
    source_id        TEXT NOT NULL,
    relation         TEXT NOT NULL,
    target_type      TEXT NOT NULL,
    target_id        TEXT NOT NULL,
    valid_from       TEXT NOT NULL,
    valid_to         TEXT,
    confidence       REAL,
    agent_id         TEXT NOT NULL,
    source_event_ids TEXT NOT NULL,
    created_by       TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    model            TEXT,
    provider         TEXT
);
CREATE INDEX edges_source ON edges(source_id, relation);
CREATE INDEX edges_target ON edges(target_id, relation);
CREATE UNIQUE INDEX edges_unique ON edges(source_id, relation, target_id) WHERE valid_to IS NULL;

CREATE TABLE embeddings (
    owner_type TEXT NOT NULL,
    owner_id   TEXT NOT NULL,
    model      TEXT NOT NULL,
    dim        INTEGER NOT NULL,
    vector     BLOB NOT NULL,
    text_sha   TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (owner_type, owner_id, model)
);

CREATE VIRTUAL TABLE memory_fts USING fts5(
    owner_type UNINDEXED,
    owner_id UNINDEXED,
    text,
    tokenize = 'unicode61 remove_diacritics 2'
);
