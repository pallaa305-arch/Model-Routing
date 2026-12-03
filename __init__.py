"""Hermes plugin entry point for free_model_router."""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Dict, List, Optional

from hermes_cli.plugins import PluginContext

from .providers_catalog import load_cached_catalog
from .router_engine import (
    ALL_CAPABILITIES,
    classify_model,
    detect_needed_capabilities,
    get_cooldown_status,
    rank_models_for_capability,
    route_and_execute,
)

logger = logging.getLogger("free_model_router.plugin")

_SYSTEM_PROMPT_POLICY = (
    "## Free Model Router (Active)\n"
    "You have automatic multi-provider free-model routing (`free_model_route`, `free_models_refresh`, "
    "`free_model_status`) across Nous Research, Gemini, Groq, NVIDIA NIM, Cohere, Cloudflare Workers AI, "
    "OpenRouter, OpenCode Zen, Ollama (local & cloud), Hugging Face, Mistral, SiliconFlow, and GitHub Models.\n"
    "- When a turn requires specialized work (`coding`, `reasoning`, `thinking`, `vision`, `writing`, "
    "`tool_calling`, `agentic`) or combines multiple capabilities, call `free_model_route` to offload/route "
    "to the highest-ranked free model(s) with automatic rate-limit fallback.\n"
    "- For simple casual chat, reply directly without extra tool calls."
)


def register(ctx: PluginContext) -> None:
    """Register tools, session prompt policy, and automatic per-turn hooks."""
    _register_refresh_tool(ctx)
    _register_route_tool(ctx)
    _register_status_tool(ctx)
    _register_system_prompt(ctx)
    _register_hooks(ctx)
    logger.info("free_model_router: registered tools, system prompt policy, and hooks")


def _register_system_prompt(ctx: PluginContext) -> None:
    try:
        ctx.register_system_prompt_section(
            id="free_model_router_policy",
            content=_SYSTEM_PROMPT_POLICY,
            position="after_memory",
            max_chars=700,
        )
    except Exception as exc:
        logger.debug("free_model_router: could not register system prompt section: %s", exc)


def _extract_user_text(user_message: Any) -> str:
    if isinstance(user_message, str):
        return user_message
    if isinstance(user_message, dict):
        content = user_message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(
                str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"
            )
    return str(user_message or "")


def _register_hooks(ctx: PluginContext) -> None:
    def on_session_start(**_: Any) -> None:
        def _warm() -> None:
            try:
                load_cached_catalog(force_refresh=False, classifier_fn=classify_model)
            except Exception as exc:
                logger.debug("free_model_router: background catalog warm failed: %s", exc)

        try:
            from agent.memory_provider import spawn_context_thread
            spawn_context_thread(target=_warm, name="free-model-router-warm")
        except Exception:
            threading.Thread(target=_warm, name="free-model-router-warm", daemon=True).start()

    def pre_llm_call(**kwargs: Any) -> Optional[Dict[str, str]]:
        # Only annotate on turn 1 (or when user_message is present) to avoid token bloat
        user_message = kwargs.get("user_message")
        if user_message is None:
            return None
        text = _extract_user_text(user_message).strip()
        if not text:
            return None
        has_image = isinstance(user_message, list) or (
            isinstance(user_message, dict) and isinstance(user_message.get("content"), list)
        )
        caps = detect_needed_capabilities(text, has_image=has_image)
        if caps == ["chat"]:
            return None
        return {
            "context": f"[free_model_router] Detected capabilities: {', '.join(caps)}. Prefer `free_model_route` to use specialized free models."
        }

    ctx.register_hook(hook_name="on_session_start", callback=on_session_start)
    ctx.register_hook(hook_name="pre_llm_call", callback=pre_llm_call)


def _register_refresh_tool(ctx: PluginContext) -> None:
    def handler(args: Dict[str, Any], **_: Any) -> str:
        force = bool(args.get("force", True))
        try:
            catalog = load_cached_catalog(force_refresh=force, classifier_fn=classify_model)
            top_by_cap: Dict[str, List[str]] = {}
            for cap in ALL_CAPABILITIES:
                ranked = rank_models_for_capability(catalog, cap)[:3]
                top_by_cap[cap] = [f"{m.provider}/{m.model_id} (score={m.scores.get(cap)})" for m in ranked]
            return json.dumps(
                {
                    "success": True,
                    "total_free_models": len(catalog.get("models") or []),
                    "provider_status": catalog.get("provider_status"),
                    "top_models_by_capability": top_by_cap,
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            logger.error("free_models_refresh failed: %s", exc, exc_info=True)
            return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)

    ctx.register_tool(
        name="free_models_refresh",
        toolset="free_model_router",
        description=(
            "Discover and cache all currently available free-tier AI models across configured providers "
            "(Nous Research, Gemini, Groq, NVIDIA NIM, Cohere, Cloudflare Workers AI, OpenRouter, OpenCode Zen, "
            "Ollama local/cloud, Hugging Face, Mistral, SiliconFlow, GitHub Models) "
            "and rank them by capability (coding, reasoning, thinking, tool_calling, agentic, vision, writing, chat)."
        ),
        schema={
            "type": "object",
            "properties": {
                "force": {
                    "type": "boolean",
                    "description": "Force live API refresh instead of reading the 6h cache (default true).",
                    "default": True,
                }
            },
        },
        handler=handler,
    )


def _register_route_tool(ctx: PluginContext) -> None:
    def handler(args: Dict[str, Any], **_: Any) -> str:
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            return json.dumps({"success": False, "error": "prompt is required"}, ensure_ascii=False)

        capabilities = args.get("capabilities")
        if isinstance(capabilities, str):
            capabilities = [c.strip() for c in capabilities.split(",") if c.strip()]
        elif not isinstance(capabilities, list):
            capabilities = None

        tools = args.get("tools")
        if isinstance(tools, str):
            try:
                tools = json.loads(tools)
            except json.JSONDecodeError:
                return json.dumps({"success": False, "error": "tools must be valid JSON"}, ensure_ascii=False)

        try:
            result = route_and_execute(
                prompt=prompt,
                capabilities=capabilities,
                system_prompt=args.get("system_prompt"),
                image_source=args.get("image_source"),
                tools=tools if isinstance(tools, list) else None,
                max_tokens=int(args.get("max_tokens") or 2048),
                temperature=float(args.get("temperature") if args.get("temperature") is not None else 0.3),
                force_refresh=bool(args.get("force_refresh", False)),
            )
            result["success"] = True
            return json.dumps(result, ensure_ascii=False)
        except Exception as exc:
            logger.error("free_model_route failed: %s", exc, exc_info=True)
            return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)

    ctx.register_tool(
        name="free_model_route",
        toolset="free_model_router",
        description=(
            "Route a prompt across the best free models from all configured providers. "
            "Uses 1 model for single-capability tasks (e.g. chat, coding, writing) to save tokens, "
            "or a multi-model pipeline when multiple capabilities are needed in one input "
            "(e.g. vision -> thinking/reasoning -> coding/tool_calling), with automatic rate-limit fallback."
        ),
        schema={
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The user task or prompt to execute.",
                },
                "capabilities": {
                    "type": ["array", "string"],
                    "items": {"type": "string"},
                    "description": (
                        "Optional explicit list of capabilities from: coding, reasoning, thinking, "
                        "tool_calling, agentic, vision, writing, chat. Omit for automatic detection."
                    ),
                },
                "system_prompt": {
                    "type": "string",
                    "description": "Optional system instruction for the final execution model.",
                },
                "image_source": {
                    "type": "string",
                    "description": "Optional image URL or local file path for vision tasks.",
                },
                "tools": {
                    "type": ["array", "string"],
                    "description": "Optional OpenAI-format tool definitions for tool_calling/agentic tasks.",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Max output tokens per stage (default 2048).",
                    "default": 2048,
                },
                "temperature": {
                    "type": "number",
                    "description": "Sampling temperature (default 0.3).",
                    "default": 0.3,
                },
                "force_refresh": {
                    "type": "boolean",
                    "description": "Force refreshing free model list before routing (default false).",
                    "default": False,
                },
            },
            "required": ["prompt"],
        },
        handler=handler,
    )


def _register_status_tool(ctx: PluginContext) -> None:
    def handler(args: Dict[str, Any], **_: Any) -> str:
        capability = args.get("capability")
        limit = int(args.get("limit") or 5)
        try:
            catalog = load_cached_catalog(force_refresh=False, classifier_fn=classify_model)
            payload: Dict[str, Any] = {
                "success": True,
                "total_free_models": len(catalog.get("models") or []),
                "provider_status": catalog.get("provider_status"),
                "active_cooldowns": get_cooldown_status(),
            }
            if capability:
                ranked = rank_models_for_capability(catalog, str(capability))[:limit]
                payload["ranked_models"] = [
                    {
                        "provider": m.provider,
                        "model_id": m.model_id,
                        "score": m.scores.get(str(capability)),
                        "context_length": m.context_length,
                        "vision": m.supports_vision,
                        "tools": m.supports_tools,
                        "reasoning": m.supports_reasoning,
                    }
                    for m in ranked
                ]
            return json.dumps(payload, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)

    ctx.register_tool(
        name="free_model_status",
        toolset="free_model_router",
        description=(
            "Show cached free-model counts per provider, active rate-limit cooldowns, "
            "and optionally the top-ranked free models for a specific capability."
        ),
        schema={
            "type": "object",
            "properties": {
                "capability": {
                    "type": "string",
                    "description": "Optional capability to inspect top models for (coding, reasoning, thinking, tool_calling, agentic, vision, writing, chat).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max models to list when capability is specified (default 5).",
                    "default": 5,
                },
            },
        },
        handler=handler,
    )
