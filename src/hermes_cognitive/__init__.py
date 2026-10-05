"""Entidad cognitiva persistente sobre Hermes Agent.

La lógica vive aquí, independiente de Hermes. Los dos plugins de ``plugins/`` son
puertas de entrada delgadas: ``cognitive`` (memory provider) y ``cognitive-hooks``
(tareas auxiliares, ``ctx.llm`` y el comando ``hermes cog``).
"""

__version__ = "0.1.0"
