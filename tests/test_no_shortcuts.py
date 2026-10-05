"""A9: ninguna llamada a un LLM sale por fuera del selector de Hermes.

Más dos trampas de carga de Hermes que romperían la entidad en silencio.
"""

import ast
import re
import unittest

from helpers import REPO

CODE_DIRS = [REPO / "src", REPO / "plugins"]
FORBIDDEN_MODULES = {"openai", "anthropic", "litellm", "google.generativeai", "google.genai", "mistralai",
                     "cohere", "groq", "together"}
KEY_PATTERN = re.compile(r"""environ(?:\.get)?\s*[\[(]\s*["'][A-Z0-9_]*(API_KEY|TOKEN|SECRET)""")


def _python_files():
    for base in CODE_DIRS:
        yield from base.rglob("*.py")


class NoShortcutsTest(unittest.TestCase):
    def test_no_provider_sdk_imports(self):
        offenders = []
        for path in _python_files():
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for name in names:
                    if any(name == m or name.startswith(m + ".") for m in FORBIDDEN_MODULES):
                        offenders.append(f"{path.relative_to(REPO)}: {name}")
        self.assertEqual(offenders, [], "usa hermes_cognitive.llm (ctx.llm), no SDKs de proveedores")

    def test_no_api_key_reads(self):
        offenders = [str(p.relative_to(REPO)) for p in _python_files()
                     if KEY_PATTERN.search(p.read_text(encoding="utf-8"))]
        self.assertEqual(offenders, [], "las llaves las maneja Hermes, nunca el plugin")

    def test_hooks_plugin_is_not_mistaken_for_a_memory_provider(self):
        # Hermes clasifica como "exclusivo" (y no carga como plugin general) a cualquier
        # __init__.py cuyos primeros 8192 caracteres mencionen estos marcadores.
        source = (REPO / "plugins" / "cognitive-hooks" / "__init__.py").read_text(encoding="utf-8")[:8192]
        for marker in ("register_memory_provider", "MemoryProvider", "register_cron_scheduler", "CronScheduler"):
            self.assertNotIn(marker, source)

    def test_memory_provider_plugin_is_detected_as_one(self):
        source = (REPO / "plugins" / "cognitive" / "__init__.py").read_text(encoding="utf-8")[:8192]
        self.assertIn("register_memory_provider", source)
