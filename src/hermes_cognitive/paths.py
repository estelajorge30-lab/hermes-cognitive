"""Rutas de datos, siempre derivadas del ``hermes_home`` del perfil (nunca ``~/.hermes`` fijo)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

PLUGIN_DATA_NAME = "cognitive"


def resolve_home(hermes_home: Optional[Union[str, Path]] = None) -> Path:
    if hermes_home:
        return Path(hermes_home)
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home())


def data_dir(hermes_home: Optional[Union[str, Path]] = None) -> Path:
    path = resolve_home(hermes_home) / "plugin-data" / PLUGIN_DATA_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def db_path(hermes_home: Optional[Union[str, Path]] = None) -> Path:
    return data_dir(hermes_home) / "cognitive.db"


def config_path(hermes_home: Optional[Union[str, Path]] = None) -> Path:
    return data_dir(hermes_home) / "config.json"


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
