"""Capa de almacenamiento.

Capas lógicas separadas (§55): ledger, structured, vector, graph, blobs. En F0–F2 comparten
un único archivo SQLite; la lógica cognitiva solo habla con estas interfaces, nunca con SQL
directo, para poder migrar a PostgreSQL sin tocarla (D1).
"""
