-- F0: identidad mínima (A7), blobs y ledger inmutable con cadena de hashes (A6, §19).

CREATE TABLE agents (
    agent_id        TEXT PRIMARY KEY,
    lineage_id      TEXT NOT NULL,
    parent_agent_id TEXT REFERENCES agents(agent_id),
    fork_event_id   TEXT,
    canonical       INTEGER NOT NULL DEFAULT 1,
    display_name    TEXT,
    created_at      TEXT NOT NULL
);

-- Contenido grande (salidas de herramientas, imágenes) direccionado por su sha256.
CREATE TABLE blobs (
    sha256     TEXT PRIMARY KEY,
    size       INTEGER NOT NULL,
    encoding   TEXT NOT NULL,
    content    BLOB NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE events (
    seq             INTEGER PRIMARY KEY,
    event_id        TEXT NOT NULL UNIQUE,
    agent_id        TEXT NOT NULL REFERENCES agents(agent_id),
    ts              TEXT NOT NULL,
    source          TEXT NOT NULL,
    kind            TEXT NOT NULL,
    session_id      TEXT,
    turn_index      INTEGER,
    author          TEXT,
    payload         TEXT NOT NULL,
    model           TEXT,
    provider        TEXT,
    agent_version   TEXT NOT NULL,
    hermes_version  TEXT,
    parent_event_id TEXT,
    prev_hash       TEXT NOT NULL,
    hash            TEXT NOT NULL UNIQUE
);

CREATE INDEX events_session ON events(session_id, seq);
CREATE INDEX events_kind ON events(kind, seq);

CREATE TRIGGER events_append_only_update BEFORE UPDATE ON events
BEGIN
    SELECT RAISE(ABORT, 'ledger is append-only');
END;

CREATE TRIGGER events_append_only_delete BEFORE DELETE ON events
BEGIN
    SELECT RAISE(ABORT, 'ledger is append-only');
END;

CREATE TRIGGER blobs_immutable_update BEFORE UPDATE ON blobs
BEGIN
    SELECT RAISE(ABORT, 'blobs are immutable');
END;

CREATE TRIGGER blobs_immutable_delete BEFORE DELETE ON blobs
BEGIN
    SELECT RAISE(ABORT, 'blobs are immutable');
END;

-- Contabilidad del importador (mutable a propósito: no es experiencia, es un cursor).
CREATE TABLE import_cursor (
    source_key      TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    last_message_id INTEGER NOT NULL,
    updated_at      TEXT NOT NULL,
    PRIMARY KEY (source_key, session_id)
);
