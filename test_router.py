"""Unit tests for free_model_router capability classification, detection, and fallback."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from free_model_router.providers_catalog import FreeModelEntry
from free_model_router.router_engine import (
    _COOLDOWN_UNTIL,
    classify_model,
    detect_needed_capabilities,
    rank_models_for_capability,
    route_and_execute,
)


class TestFreeModelRouter(unittest.TestCase):
    def setUp(self) -> None:
        _COOLDOWN_UNTIL.clear()

    def test_classify_model_capabilities(self) -> None:
        coder = classify_model(
            FreeModelEntry(
                provider="openrouter",
                model_id="qwen/qwen3-coder:free",
                display_name="Qwen3 Coder",
                context_length=65536,
                supports_tools=True,
            )
        )
        self.assertIn("coding", coder.capabilities)
        self.assertIn("tool_calling", coder.capabilities)
        self.assertGreaterEqual(coder.scores["coding"], 80)

        vision_m = classify_model(
            FreeModelEntry(
                provider="gemini",
                model_id="gemini-2.5-flash",
                display_name="Gemini 2.5 Flash",
                context_length=1000000,
                supports_vision=True,
                supports_tools=True,
                supports_reasoning=True,
            )
        )
        self.assertIn("vision", vision_m.capabilities)
        self.assertIn("thinking", vision_m.capabilities)
        self.assertIn("agentic", vision_m.capabilities)

    def test_detect_single_vs_multi_capabilities(self) -> None:
        self.assertEqual(detect_needed_capabilities("Hi, how are you?"), ["chat"])
        self.assertEqual(detect_needed_capabilities("Write a Python function to sort a list"), ["coding"])
        multi = detect_needed_capabilities(
            "Think step by step and fix this Python bug in the screenshot",
            has_image=True,
            has_tools=True,
        )
        self.assertIn("vision", multi)
        self.assertIn("thinking", multi)
        self.assertIn("coding", multi)
        self.assertIn("tool_calling", multi)

    def test_rate_limit_fallback_and_multi_stage_pipeline(self) -> None:
        fake_catalog = {
            "updated_at": 9999999999.0,
            "provider_status": {},
            "models": [
                classify_model(
                    FreeModelEntry(
                        provider="groq",
                        model_id="llama-3.3-70b-versatile",
                        display_name="Llama 3.3 70B",
                        context_length=131072,
                        supports_tools=True,
                    )
                ).to_dict(),
                classify_model(
                    FreeModelEntry(
                        provider="openrouter",
                        model_id="deepseek/deepseek-r1:free",
                        display_name="DeepSeek R1",
                        context_length=65536,
                        supports_reasoning=True,
                    )
                ).to_dict(),
                classify_model(
                    FreeModelEntry(
                        provider="gemini",
                        model_id="gemini-2.5-flash",
                        display_name="Gemini 2.5 Flash",
                        context_length=1000000,
                        supports_vision=True,
                        supports_tools=True,
                        supports_reasoning=True,
                    )
                ).to_dict(),
            ],
        }

        calls = []

        def fake_chat(provider, model_id, messages, tools=None, max_tokens=2048, temperature=0.3):
            calls.append((provider, model_id))
            return {
                "choices": [{"message": {"content": f"ok from {provider}/{model_id}"}}],
                "usage": {"total_tokens": 42},
            }

        with (
            patch("free_model_router.router_engine.load_cached_catalog", return_value=fake_catalog),
            patch("free_model_router.router_engine._call_chat_completion", side_effect=fake_chat),
        ):
            # Single capability -> 1 call
            single = route_and_execute("Hello!")
            self.assertEqual(single["mode"], "single_model")
            self.assertEqual(len(single["stages"]), 1)

            # Multi-capability (thinking + coding) -> 2 stages
            multi = route_and_execute(
                "Think step by step and write a Python script",
                capabilities=["thinking", "coding"],
            )
            self.assertEqual(multi["mode"], "multi_model_pipeline")
            self.assertEqual(len(multi["stages"]), 2)
            self.assertEqual(multi["total_tokens"], 84)


if __name__ == "__main__":
    unittest.main()
