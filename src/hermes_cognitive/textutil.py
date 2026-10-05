"""Normalización de texto en español para matching y búsqueda léxica."""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = frozenset("""
a al algo algunas algunos ante antes aquel aquella aquello aqui así aun aunque bajo bien cada casi como con
contra cual cuales cuando cuanto de del desde donde dos el ella ellas ellos en entre era eran es esa esas ese
eso esos esta estaba estado estamos estan estar estas este esto estos fue fueron ha habia habiamos han hasta hay
la las le les lo los mas me mi mis mucho muy nada ni no nos nosotros nuestra nuestro o otra otro para pero poco
por porque que quien se sea segun ser si sin sobre solo son su sus tambien tan tanto te tenemos tener tiene
todo todos tu tus un una unas uno unos ya yo hola dime decir quiero puedes podemos vamos sigamos hablamos
""".split())

_WORD = re.compile(r"[\w][\w\-]*", re.UNICODE)


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", strip_accents(text or "").lower()).strip()


def tokens(text: str, *, drop_stopwords: bool = True, min_len: int = 2) -> list[str]:
    words = _WORD.findall(normalize(text))
    # Los números se conservan aunque sean de una cifra ("etapa 2", "versión 3").
    return [w for w in words if (len(w) >= min_len or w.isdigit()) and not (drop_stopwords and w in STOPWORDS)]


def fts_query(text: str, limit: int = 12) -> str:
    """Consulta FTS5 segura: términos entre comillas unidos con OR (sin sintaxis del usuario)."""
    seen, terms = set(), []
    for word in tokens(text):
        if word not in seen:
            seen.add(word)
            terms.append('"' + word.replace('"', "") + '"')
        if len(terms) >= limit:
            break
    return " OR ".join(terms)


def clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
