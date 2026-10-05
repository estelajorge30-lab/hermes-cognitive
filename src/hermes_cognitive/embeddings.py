"""Embeddings locales con Ollama (D3): la única pieza fuera del selector de Hermes.

``ctx.llm`` solo hace completions, así que los embeddings van a la API local de Ollama. La
configuración vive en ``plugin-data/cognitive/config.json`` y se edita con
``hermes memory setup``. F0 solo verifica disponibilidad; el cálculo llega en F1.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from . import paths

DEFAULTS = {
    "embedding_backend": "ollama",
    "ollama_url": "http://localhost:11434",
    "embedding_model": "bge-m3",
}


def config_schema() -> List[Dict[str, Any]]:
    return [
        {"key": "embedding_backend", "description": "Motor de embeddings",
         "default": DEFAULTS["embedding_backend"], "choices": ["ollama", "off"]},
        {"key": "ollama_url", "description": "URL local de Ollama", "default": DEFAULTS["ollama_url"]},
        {"key": "embedding_model", "description": "Modelo de embeddings en Ollama",
         "default": DEFAULTS["embedding_model"]},
    ]


def load_config(hermes_home: Optional[str] = None) -> Dict[str, Any]:
    path = paths.config_path(hermes_home)
    stored: Dict[str, Any] = {}
    if path.exists():
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stored = {}
    return {**DEFAULTS, **{k: v for k, v in stored.items() if k in DEFAULTS}}


def save_config(values: Dict[str, Any], hermes_home: str) -> None:
    current = load_config(hermes_home)
    current.update({k: v for k, v in values.items() if k in DEFAULTS})
    paths.atomic_write_text(paths.config_path(hermes_home), json.dumps(current, indent=2))


def _request(url: str, payload: Optional[dict] = None, timeout: float = 5.0) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def status(hermes_home: Optional[str] = None) -> Dict[str, Any]:
    """¿Ollama responde y tiene el modelo? Nunca lanza: devuelve un diagnóstico."""
    cfg = load_config(hermes_home)
    report: Dict[str, Any] = {"backend": cfg["embedding_backend"], "model": cfg["embedding_model"],
                              "url": cfg["ollama_url"], "reachable": False, "model_installed": False}
    if cfg["embedding_backend"] != "ollama":
        return report
    try:
        tags = _request(cfg["ollama_url"].rstrip("/") + "/api/tags")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        report["error"] = f"Ollama no responde ({exc.__class__.__name__})"
        return report
    report["reachable"] = True
    names = {m.get("name", "") for m in tags.get("models", [])}
    wanted = cfg["embedding_model"]
    report["model_installed"] = any(n == wanted or n.startswith(wanted + ":") for n in names)
    return report


def embed(texts: List[str], hermes_home: Optional[str] = None, timeout: float = 60.0) -> Dict[str, Any]:
    cfg = load_config(hermes_home)
    if cfg["embedding_backend"] != "ollama":
        raise RuntimeError("embeddings desactivados en la configuración")
    resp = _request(cfg["ollama_url"].rstrip("/") + "/api/embed",
                    {"model": cfg["embedding_model"], "input": texts}, timeout=timeout)
    vectors = resp.get("embeddings") or []
    return {"model": cfg["embedding_model"], "dim": len(vectors[0]) if vectors else 0, "vectors": vectors}
