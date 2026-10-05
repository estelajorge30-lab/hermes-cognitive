"""El adaptador LLM solo habla con ctx.llm y siempre por una tarea registrada."""

import unittest
from dataclasses import dataclass, field

import helpers  # noqa: F401  (agrega src/ al path)

from hermes_cognitive import llm


@dataclass
class _Usage:
    input_tokens: int = 3
    output_tokens: int = 5
    cost_usd: float = None


@dataclass
class _Result:
    text: str = '{"ok": true}'
    parsed: dict = field(default_factory=lambda: {"ok": True})
    provider: str = "openai-codex"
    model: str = "gpt-6-luna"
    usage: _Usage = field(default_factory=_Usage)


class _FakeFacade:
    def __init__(self):
        self.calls = []

    def complete_structured(self, **kwargs):
        self.calls.append(kwargs)
        return _Result()


class LlmAdapterTest(unittest.TestCase):
    def tearDown(self):
        llm.bind(None)

    def test_unbound_raises_a_clear_error(self):
        llm.bind(None)
        with self.assertRaises(llm.LlmUnavailable):
            llm.complete_structured("cognitive_processor", instructions="x", text="y")

    def test_unknown_task_is_rejected(self):
        llm.bind(_FakeFacade())
        with self.assertRaises(ValueError):
            llm.complete_structured("otra_cosa", instructions="x", text="y")

    def test_a_hung_call_is_cut_by_the_wall_clock_guard(self):
        import threading
        from unittest import mock
        release = threading.Event()

        class HangingFacade:
            def complete_structured(self, **kwargs):
                release.wait(5)  # simula un stream que no avanza
                return _Result()

        llm.bind(HangingFacade())
        with mock.patch.object(llm, "_guard_seconds", return_value=0.2):
            with self.assertRaises(llm.LlmTimeout):
                llm.complete_structured("cognitive_processor", instructions="x", text="y")
        release.set()

    def test_routes_through_task_and_reports_what_hermes_resolved(self):
        facade = _FakeFacade()
        llm.bind(facade)
        result = llm.complete_structured("cognitive_judge", instructions="i", text="t",
                                         json_schema={"type": "object"})
        self.assertEqual(facade.calls[0]["task"], "cognitive_judge")
        self.assertNotIn("model", facade.calls[0])
        self.assertNotIn("provider", facade.calls[0])
        self.assertEqual((result.provider, result.model, result.parsed), ("openai-codex", "gpt-6-luna", {"ok": True}))
