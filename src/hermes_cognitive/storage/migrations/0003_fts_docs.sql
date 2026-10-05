-- Mapa dueño → rowid del índice FTS. Sin esto, actualizar un documento obligaba a buscarlo por
-- una columna no indexada del FTS (recorrido completo por escritura: cuadrático con los años).
CREATE TABLE fts_docs (
    owner_id  TEXT PRIMARY KEY,
    fts_rowid INTEGER NOT NULL
);

INSERT INTO fts_docs (owner_id, fts_rowid) SELECT owner_id, MAX(rowid) FROM memory_fts GROUP BY owner_id;
