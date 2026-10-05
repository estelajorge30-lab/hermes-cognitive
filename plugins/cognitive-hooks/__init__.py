"""Plugin general ``cognitive-hooks`` (se activa en ``plugins.enabled``).

Existe separado del memory provider porque Hermes nunca carga un memory provider como plugin
general, y estas tres cosas necesitan el ``ctx`` completo:
- registrar las tareas auxiliares en el selector de modelos (A9)
- enlazar ``ctx.llm`` para que toda la entidad llame a los modelos por el selector
- el comando ``hermes cog``

Ojo: este archivo no debe nombrar la clase base de los proveedores de memoria; Hermes detecta el
tipo de plugin leyendo el código fuente y lo trataría como exclusivo.
"""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from hermes_cognitive import cli, llm, runtime  # noqa: E402
from hermes_cognitive.tasks import AUX_TASKS  # noqa: E402


def _on_post_api_request(**kwargs):
    runtime.record_api_request(**kwargs)


def register(ctx):
    for task in AUX_TASKS:
        ctx.register_auxiliary_task(
            task.key, display_name=task.display_name, description=task.description, defaults=dict(task.defaults),
        )
    llm.bind(ctx.llm)
    ctx.register_hook("post_api_request", _on_post_api_request)
    ctx.register_cli_command(
        "cog", help="Entidad cognitiva: estado, ledger, importación, modelos y embeddings",
        setup_fn=cli.setup, handler_fn=cli.dispatch,
        description="Inspección y mantenimiento de la entidad cognitiva persistente",
    )
