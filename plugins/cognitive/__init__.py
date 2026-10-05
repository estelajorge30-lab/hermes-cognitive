"""Memory provider ``cognitive``: se activa con ``memory.provider: cognitive``.

Puerta delgada: la lógica vive en ``src/hermes_cognitive`` del repo. Este directorio se
instala como symlink en ``$HERMES_HOME/plugins/cognitive``, así que se resuelve el symlink
para encontrar el repo.
"""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from hermes_cognitive.provider import CognitiveProvider  # noqa: E402


def register(ctx):
    ctx.register_memory_provider(CognitiveProvider())
