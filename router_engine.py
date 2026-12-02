"""Capability classifier and smart single/multi-model router for free_model_router."""

from __future__ import annotations

import base64
import json
import mimetypes
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .providers_catalog import (
    PROVIDER_MAP,
    FreeModelEntry,
    _resolve_ollama_local_urls,
    load_cached_catalog,
    resolve_secret,
)

ALL_CAPABILITIES: Tuple[str, ...] = (
    "coding",
    "reasoning",
    "thinking",
    "tool_calling",
    "agentic",
    "vision",
    "writing",
    "chat",
)

# In-memory cooldown map: (provider, model_id) -> monotonic expiry timestamp
_COOLDOWN_UNTIL: Dict[Tuple[str, str], float] = {}
DEFAULT_COOLDOWN_SECONDS = 90.0
CHAT_TIMEOUT_SECONDS = 60


def _size_bonus(model_id: str) -> int:
    low = model_id.lower()
    if any(s in low for s in ("405b", "235b", "120b", "90b", "72b", "70b", "671b", "pro")):
        return 14
    if any(s in low for s in ("32b", "27b", "24b", "22b", "14b")):
        return 10
    if any(s in low for s in ("11b", "9b", "8b", "7b")):
        return 6
    return 4


def classify_model(entry: FreeModelEntry) -> FreeModelEntry:
    """Score a FreeModelEntry across all supported capabilities."""
    low = entry.model_id.lower()
    size_pts = _size_bonus(low)
    scores: Dict[str, int] = {}

    # 1. Vision
    if entry.supports_vision:
        v_score = 70 + size_pts
        if "gemini-2.5" in low or "llama-4" in low or "qwen2.5-vl" in low or "qwen-vl" in low:
            v_score += 12
        scores["vision"] = min(100, v_score)

    # 2. Thinking / Reasoning
    is_thinker = entry.supports_reasoning or any(
        k in low for k in ("r1", "qwq", "thinking", "reason", "deephermes", "gemini-2.5", "qwen3")
    )
    if is_thinker:
        t_score = 74 + size_pts
        if any(k in low for k in ("deepseek-r1", "qwq", "gemini-2.5-pro", "gemini-2.5-flash", "deephermes")):
            t_score += 12
        scores["thinking"] = min(100, t_score)
        scores["reasoning"] = min(100, t_score)
    else:
        scores["reasoning"] = min(85, 50 + size_pts)

    # 3. Coding
    c_score = 52 + size_pts
    if any(k in low for k in ("coder", "codestral", "devstral", "starcoder")):
        c_score += 28
    elif any(k in low for k in ("deepseek", "qwen3", "qwen2.5", "gemini-2.5", "gpt-oss", "hermes")):
        c_score += 18
    if entry.context_length >= 32768:
        c_score += 5
    scores["coding"] = min(100, c_score)

    # 4. Tool calling
    if entry.supports_tools:
        tc_score = 70 + size_pts
        if any(k in low for k in ("hermes", "gemini-2", "llama-3.3", "llama-4", "qwen", "gpt-oss")):
            tc_score += 12
        scores["tool_calling"] = min(100, tc_score)

    # 5. Agentic (requires tools + solid reasoning + decent context)
    if entry.supports_tools and entry.context_length >= 16384:
        ag_score = int((scores.get("tool_calling", 60) * 0.55) + (scores.get("reasoning", 60) * 0.45))
        if "hermes" in low or "gemini-2.5" in low or "qwen3" in low:
            ag_score += 6
        scores["agentic"] = min(100, ag_score)

    # 6. Writing
    w_score = 55 + size_pts
    if any(k in low for k in ("hermes", "llama-3.3", "llama-4", "gemma", "mistral", "gemini")):
        w_score += 15
    scores["writing"] = min(100, w_score)

    # 7. Normal Chat (favors fast/low-latency models)
    ch_score = 60
    if any(k in low for k in ("flash-lite", "flash", "instant", "mini", "nano", "8b", "7b", "4b")):
        ch_score += 22
    if entry.provider in ("groq", "gemini", "ollama-local"):
        ch_score += 10
    scores["chat"] = min(100, ch_score)

    entry.scores = scores
    entry.capabilities = [cap for cap, sc in sorted(scores.items(), key=lambda x: x[1], reverse=True) if sc >= 60]
    return entry


def detect_needed_capabilities(
    prompt: str,
    has_image: bool = False,
    has_tools: bool = False,
) -> List[str]:
    """Fast zero-LLM-cost heuristic to detect which capabilities an input needs."""
    low = prompt.lower()
    needed: List[str] = []

    if has_image:
        needed.append("vision")

    if any(k in low for k in ("think step", "deeply", "reason", "analyze", "architecture", "tradeoff", "prove", "math", "logic", "why does")):
        needed.append("reasoning")
        if any(k in low for k in ("think", "step by step", "deeply", "complex", "r1", "prove")):
            needed.append("thinking")

    if any(k in low for k in ("code", "python", "javascript", "typescript", "bug", "fix", "function", "class", "sql", "script", "api", "refactor", "regex", "error", "traceback")):
        needed.append("coding")

    if has_tools or any(k in low for k in ("call tool", "function call", "execute", "workflow", "multi-step", "agent")):
        needed.append("tool_calling")
        if any(k in low for k in ("agent", "plan and execute", "autonomous", "workflow", "multi-step")):
            needed.append("agentic")

    prose_keywords = ("essay", "blog", "email", "story", "summarize", "summary", "article", "draft", "rewrite", "poem")
    if any(k in low for k in prose_keywords) or ("write" in low and "coding" not in needed):
        needed.append("writing")

    if not needed:
        needed.append("chat")

    # Deduplicate preserving order
    seen = set()
    return [c for c in needed if not (c in seen or seen.add(c))]


def _is_in_cooldown(provider: str, model_id: str) -> bool:
    exp = _COOLDOWN_UNTIL.get((provider, model_id))
    if exp is None:
        return False
    if time.monotonic() >= exp:
        _COOLDOWN_UNTIL.pop((provider, model_id), None)
        return False
    return True


def _mark_cooldown(provider: str, model_id: str, seconds: float = DEFAULT_COOLDOWN_SECONDS) -> None:
    _COOLDOWN_UNTIL[(provider, model_id)] = time.monotonic() + seconds


def get_cooldown_status() -> List[Dict[str, Any]]:
    now = time.monotonic()
    active = []
    for (prov, mid), exp in list(_COOLDOWN_UNTIL.items()):
        if exp > now:
            active.append({"provider": prov, "model_id": mid, "remaining_seconds": round(exp - now, 1)})
        else:
            _COOLDOWN_UNTIL.pop((prov, mid), None)
    return active


def rank_models_for_capability(
    catalog: Dict[str, Any],
    capability: str,
    exclude_providers: Optional[List[str]] = None,
) -> List[FreeModelEntry]:
    """Return free models sorted by capability score, skipping cooled-down models."""
    excluded = set(exclude_providers or [])
    candidates: List[FreeModelEntry] = []
    for raw in catalog.get("models") or []:
        entry = FreeModelEntry.from_dict(raw)
        if entry.provider in excluded:
            continue
        if not entry.scores:
            classify_model(entry)
        if capability == "vision" and not entry.supports_vision:
            continue
        if capability == "tool_calling" and not entry.supports_tools:
            continue
        if capability in entry.scores:
            candidates.append(entry)

    # Sort: non-cooled-down first, then highest score, then larger context
    candidates.sort(
        key=lambda m: (
            0 if not _is_in_cooldown(m.provider, m.model_id) else 1,
            -m.scores.get(capability, 0),
            -m.context_length,
        )
    )
    return candidates


def _encode_image_part(image_source: str) -> Dict[str, Any]:
    """Convert a URL or local file path into an OpenAI-compatible image_url content part."""
    src = image_source.strip()
    if src.startswith(("http://", "https://", "data:")):
        return {"type": "image_url", "image_url": {"url": src}}
    path = Path(src)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Image file not found: {src}")
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def _call_chat_completion(
    provider: str,
    model_id: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    max_tokens: int = 2048,
    temperature: float = 0.3,
) -> Dict[str, Any]:
    """Execute a single OpenAI-compatible chat completion call."""
    spec = PROVIDER_MAP.get(provider)
    if spec is None:
        raise ValueError(f"Unknown provider: {provider}")

    api_key = resolve_secret(spec.env_vars) if spec.env_vars else None
    if spec.requires_key and not api_key:
        raise RuntimeError(f"Missing API key for provider {provider}")

    chat_url = spec.chat_url
    if provider == "ollama-local":
        chat_url, _ = _resolve_ollama_local_urls()
    elif provider == "cloudflare":
        cf_account = resolve_secret(("CLOUDFLARE_ACCOUNT_ID",))
        if not cf_account:
            raise RuntimeError("Missing CLOUDFLARE_ACCOUNT_ID for Cloudflare Workers AI")
        chat_url = chat_url.replace("{account_id}", cf_account)

    headers: Dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "hermes-free-model-router/0.1",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body: Dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if provider == "nous":
        try:
            from agent.portal_tags import nous_portal_tags
            tags = list(nous_portal_tags())
        except Exception:
            tags = ["product=hermes-agent"]
        if not any(t.startswith("user=") for t in tags):
            tags.append("user=hermes-free-router")
        body["tags"] = tags
    if tools:
        body["tools"] = tools

    req = urllib.request.Request(
        chat_url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=CHAT_TIMEOUT_SECONDS) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)


def _execute_with_fallback(
    catalog: Dict[str, Any],
    capability: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    max_tokens: int = 2048,
    temperature: float = 0.3,
    max_attempts: int = 8,
) -> Dict[str, Any]:
    """Try ranked free models for a capability, falling back across providers on 429/errors."""
    ranked = rank_models_for_capability(catalog, capability)
    if not ranked:
        raise RuntimeError(f"No free models available for capability '{capability}'")

    # Prefer trying diverse providers first on fallback
    ordered: List[FreeModelEntry] = []
    seen_providers = set()
    remainder: List[FreeModelEntry] = []
    for m in ranked:
        if m.provider not in seen_providers:
            ordered.append(m)
            seen_providers.add(m.provider)
        else:
            remainder.append(m)
    ordered.extend(remainder)

    errors: List[str] = []
    attempts = 0
    for candidate in ordered[:max_attempts]:
        attempts += 1
        t0 = time.monotonic()
        try:
            resp = _call_chat_completion(
                provider=candidate.provider,
                model_id=candidate.model_id,
                messages=messages,
                tools=tools if capability in ("tool_calling", "agentic") else None,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            latency_ms = round((time.monotonic() - t0) * 1000, 1)
            choices = resp.get("choices") or []
            choice = choices[0] if choices and isinstance(choices[0], dict) else {}
            msg = choice.get("message") or {}
            content = msg.get("content") or msg.get("reasoning_content") or ""
            tool_calls = msg.get("tool_calls")
            if not content and not tool_calls:
                raise RuntimeError("Empty response content from provider")
            usage = resp.get("usage") or {}
            return {
                "capability": capability,
                "provider": candidate.provider,
                "model_id": candidate.model_id,
                "content": content,
                "tool_calls": tool_calls,
                "tokens_used": int(usage.get("total_tokens") or 0),
                "latency_ms": latency_ms,
                "attempts": attempts,
            }
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            if exc.code in (401, 402, 403):
                _mark_cooldown(candidate.provider, candidate.model_id, seconds=3600.0)
            elif exc.code in (429, 502, 503, 504):
                _mark_cooldown(candidate.provider, candidate.model_id)
            errors.append(f"{candidate.provider}/{candidate.model_id}: HTTP {exc.code} {err_body}")
        except Exception as exc:
            errors.append(f"{candidate.provider}/{candidate.model_id}: {exc}")

    raise RuntimeError(
        f"All {attempts} fallback attempts failed for '{capability}': " + " | ".join(errors)
    )


def route_and_execute(
    prompt: str,
    capabilities: Optional[List[str]] = None,
    system_prompt: Optional[str] = None,
    image_source: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    max_tokens: int = 2048,
    temperature: float = 0.3,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Route a request across 1 or more specialized free models based on needed capabilities."""
    catalog = load_cached_catalog(force_refresh=force_refresh, classifier_fn=classify_model)
    needed = capabilities if capabilities else detect_needed_capabilities(
        prompt, has_image=bool(image_source), has_tools=bool(tools)
    )
    needed = [c for c in needed if c in ALL_CAPABILITIES] or ["chat"]

    stages: List[Dict[str, Any]] = []
    context_notes: List[str] = []

    # Stage 1: Vision (if image provided or vision requested)
    if "vision" in needed and image_source:
        img_part = _encode_image_part(image_source)
        v_msgs = [
            {
                "role": "system",
                "content": "Extract all relevant visual details, text, UI elements, or code from the image concisely.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    img_part,
                ],
            },
        ]
        v_res = _execute_with_fallback(catalog, "vision", v_msgs, max_tokens=min(max_tokens, 1024), temperature=0.2)
        stages.append(v_res)
        if len(needed) == 1:
            return {
                "mode": "single_model",
                "detected_capabilities": needed,
                "final_response": v_res["content"],
                "tool_calls": v_res.get("tool_calls"),
                "stages": stages,
                "total_tokens": v_res["tokens_used"],
            }
        context_notes.append(f"[Vision Analysis]\n{v_res['content']}")

    remaining = [c for c in needed if c != "vision"]
    if not remaining:
        remaining = ["chat"]

    # Stage 2: Reasoning / Thinking (when paired with an execution capability like coding/writing/agentic)
    exec_caps = [c for c in remaining if c in ("coding", "tool_calling", "agentic", "writing")]
    think_caps = [c for c in remaining if c in ("thinking", "reasoning")]

    if think_caps and exec_caps:
        think_cap = "thinking" if "thinking" in think_caps else "reasoning"
        plan_msgs: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": "Produce a concise, structured technical plan / reasoning breakdown. Be brief to save tokens.",
            },
            {
                "role": "user",
                "content": prompt + ("\n\n" + "\n\n".join(context_notes) if context_notes else ""),
            },
        ]
        r_res = _execute_with_fallback(catalog, think_cap, plan_msgs, max_tokens=min(max_tokens, 1200), temperature=0.2)
        stages.append(r_res)
        context_notes.append(f"[Reasoning Plan]\n{r_res['content']}")
        final_cap = exec_caps[0]
    else:
        final_cap = remaining[0]

    # Stage 3 (or Single-Model Execution)
    final_msgs: List[Dict[str, Any]] = []
    if system_prompt:
        final_msgs.append({"role": "system", "content": system_prompt})
    user_text = prompt
    if context_notes:
        user_text = f"{prompt}\n\n---\nHelper Context:\n" + "\n\n".join(context_notes)
    final_msgs.append({"role": "user", "content": user_text})

    f_res = _execute_with_fallback(
        catalog,
        final_cap,
        final_msgs,
        tools=tools,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    stages.append(f_res)

    total_tokens = sum(s.get("tokens_used", 0) for s in stages)
    return {
        "mode": "multi_model_pipeline" if len(stages) > 1 else "single_model",
        "detected_capabilities": needed,
        "final_response": f_res["content"],
        "tool_calls": f_res.get("tool_calls"),
        "stages": stages,
        "total_tokens": total_tokens,
    }
