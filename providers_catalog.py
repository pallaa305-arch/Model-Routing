"""Provider discovery and free-model catalog builder for free_model_router."""

from __future__ import annotations

import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_CACHE_TTL_SECONDS = 6 * 3600  # 6 hours
REQUEST_TIMEOUT_SECONDS = 12

SKIP_MODEL_KEYWORDS = (
    "embed",
    "rerank",
    "whisper",
    "tts",
    "speech",
    "audio",
    "imagen",
    "veo-",
    "flux",
    "stable-diffusion",
    "sdxl",
    "aqa",
    "moderation",
    "guard",
    "bge-",
    "e5-",
    "text-embedding",
    "lyria",
)


@dataclass(frozen=True)
class ProviderSpec:
    """Static definition of a supported AI provider."""

    name: str
    display_name: str
    chat_url: str
    models_url: str
    env_vars: Tuple[str, ...]
    requires_key: bool = True
    auth_mode: str = "bearer"  # "bearer" | "gemini_query" | "none"


PROVIDER_SPECS: Tuple[ProviderSpec, ...] = (
    ProviderSpec(
        name="nous",
        display_name="Nous Research",
        chat_url="https://inference-api.nousresearch.com/v1/chat/completions",
        models_url="https://inference-api.nousresearch.com/v1/models",
        env_vars=("NOUS_API_KEY",),
    ),
    ProviderSpec(
        name="openrouter",
        display_name="OpenRouter",
        chat_url="https://openrouter.ai/api/v1/chat/completions",
        models_url="https://openrouter.ai/api/v1/models",
        env_vars=("OPENROUTER_API_KEY",),
    ),
    ProviderSpec(
        name="groq",
        display_name="Groq",
        chat_url="https://api.groq.com/openai/v1/chat/completions",
        models_url="https://api.groq.com/openai/v1/models",
        env_vars=("GROQ_API_KEY",),
    ),
    ProviderSpec(
        name="gemini",
        display_name="Google Gemini",
        chat_url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        models_url="https://generativelanguage.googleapis.com/v1beta/models",
        env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        auth_mode="gemini_query",
    ),
    ProviderSpec(
        name="nvidia",
        display_name="NVIDIA NIM",
        chat_url="https://integrate.api.nvidia.com/v1/chat/completions",
        models_url="https://integrate.api.nvidia.com/v1/models",
        env_vars=("NVIDIA_API_KEY",),
    ),
    ProviderSpec(
        name="huggingface",
        display_name="Hugging Face",
        chat_url="https://router.huggingface.co/v1/chat/completions",
        models_url="https://router.huggingface.co/v1/models",
        env_vars=("HF_TOKEN", "HUGGINGFACE_API_KEY"),
    ),
    ProviderSpec(
        name="opencode-zen",
        display_name="OpenCode Zen",
        chat_url="https://opencode.ai/zen/v1/chat/completions",
        models_url="https://opencode.ai/zen/v1/models",
        env_vars=("OPENCODE_ZEN_API_KEY", "OPENCODE_API_KEY"),
    ),
    ProviderSpec(
        name="ollama-local",
        display_name="Ollama (Local)",
        chat_url="http://localhost:11434/v1/chat/completions",
        models_url="http://localhost:11434/api/tags",
        env_vars=(),
        requires_key=False,
        auth_mode="none",
    ),
    ProviderSpec(
        name="ollama-cloud",
        display_name="Ollama (Cloud)",
        chat_url="https://ollama.com/v1/chat/completions",
        models_url="https://ollama.com/v1/models",
        env_vars=("OLLAMA_API_KEY",),
    ),
    ProviderSpec(
        name="mistral",
        display_name="Mistral AI",
        chat_url="https://api.mistral.ai/v1/chat/completions",
        models_url="https://api.mistral.ai/v1/models",
        env_vars=("MISTRAL_API_KEY",),
    ),
    ProviderSpec(
        name="cohere",
        display_name="Cohere",
        chat_url="https://api.cohere.ai/compatibility/v1/chat/completions",
        models_url="https://api.cohere.com/v2/models",
        env_vars=("COHERE_API_KEY",),
    ),
    ProviderSpec(
        name="github-models",
        display_name="GitHub Models",
        chat_url="https://models.github.ai/inference/chat/completions",
        models_url="https://models.github.ai/catalog/models",
        env_vars=("GITHUB_TOKEN",),
    ),
    ProviderSpec(
        name="cloudflare",
        display_name="Cloudflare Workers AI",
        chat_url="https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions",
        models_url="https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/models/search?task=Text+Generation&per_page=100",
        env_vars=("CLOUDFLARE_API_TOKEN",),
    ),
    ProviderSpec(
        name="siliconflow",
        display_name="SiliconFlow",
        chat_url="https://api.siliconflow.com/v1/chat/completions",
        models_url="https://api.siliconflow.com/v1/models",
        env_vars=("SILICONFLOW_API_KEY",),
    ),
)

PROVIDER_MAP: Dict[str, ProviderSpec] = {p.name: p for p in PROVIDER_SPECS}


@dataclass
class FreeModelEntry:
    """Normalized representation of a discovered free model."""

    provider: str
    model_id: str
    display_name: str
    context_length: int = 8192
    supports_vision: bool = False
    supports_tools: bool = False
    supports_reasoning: bool = False
    capabilities: List[str] = field(default_factory=list)
    scores: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FreeModelEntry":
        return cls(**data)


def get_hermes_cache_path() -> Path:
    """Return the per-profile cache file path for the free model catalog."""
    try:
        from hermes_constants import get_hermes_home
        home = Path(get_hermes_home())
    except Exception:
        home = Path.home() / ".hermes"
    cache_dir = home / "cache" / "free_model_router"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "catalog.json"


def _read_dotenv_key(var_name: str) -> Optional[str]:
    """Read a key from <HERMES_HOME>/.env (or ~/.hermes/.env) without mutating os.environ or logging."""
    candidates = []
    try:
        from hermes_constants import get_hermes_home
        candidates.append(Path(get_hermes_home()) / ".env")
    except Exception:
        pass
    default_env = Path.home() / ".hermes" / ".env"
    if default_env not in candidates:
        candidates.append(default_env)

    for env_path in candidates:
        if not env_path.is_file():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == var_name:
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val
        except Exception:
            pass
    return None


def resolve_secret(env_vars: Tuple[str, ...]) -> Optional[str]:
    """Read the first configured secret via Hermes secret_scope, env, or <HERMES_HOME>/.env."""
    for var in env_vars:
        try:
            from agent.secret_scope import get_secret
            val = get_secret(var)
            if val:
                return str(val).strip()
        except Exception:
            pass
        val = os.getenv(var)
        if val:
            return val.strip()
        val = _read_dotenv_key(var)
        if val:
            return val
    return None


def _resolve_ollama_local_urls() -> Tuple[str, str]:
    base = (resolve_secret(("OLLAMA_BASE_URL",)) or "http://localhost:11434").rstrip("/")
    if base.endswith("/v1"):
        base_root = base[:-3]
    else:
        base_root = base
    return f"{base_root}/v1/chat/completions", f"{base_root}/api/tags"


def _http_get_json(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = REQUEST_TIMEOUT_SECONDS) -> Any:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)


def _is_non_chat_model(model_id: str) -> bool:
    low = model_id.lower()
    return any(kw in low for kw in SKIP_MODEL_KEYWORDS)


def _is_openrouter_free(item: Dict[str, Any]) -> bool:
    mid = str(item.get("id", ""))
    if mid.endswith(":free"):
        return True
    pricing = item.get("pricing") or {}
    try:
        p_in = float(pricing.get("prompt", "1") or 1)
        p_out = float(pricing.get("completion", "1") or 1)
        return p_in == 0.0 and p_out == 0.0
    except (TypeError, ValueError):
        return False


def _parse_openrouter_model(item: Dict[str, Any]) -> Optional[FreeModelEntry]:
    if not _is_openrouter_free(item):
        return None
    mid = str(item.get("id", "")).strip()
    if not mid or _is_non_chat_model(mid):
        return None
    arch = item.get("architecture") or {}
    in_mods = [str(m).lower() for m in (arch.get("input_modalities") or [])]
    modality_str = str(arch.get("modality", "")).lower()
    supported_params = [str(p).lower() for p in (item.get("supported_parameters") or [])]

    supports_vision = ("image" in in_mods) or ("image" in modality_str)
    supports_tools = ("tools" in supported_params) or ("tool_choice" in supported_params)
    supports_reasoning = (
        ("reasoning" in supported_params)
        or ("include_reasoning" in supported_params)
        or any(k in mid.lower() for k in ("r1", "qwq", "thinking", "reason"))
    )
    ctx = int(item.get("context_length") or 8192)
    return FreeModelEntry(
        provider="openrouter",
        model_id=mid,
        display_name=str(item.get("name") or mid),
        context_length=ctx,
        supports_vision=supports_vision,
        supports_tools=supports_tools,
        supports_reasoning=supports_reasoning,
    )


def _parse_gemini_models(payload: Dict[str, Any]) -> List[FreeModelEntry]:
    entries: List[FreeModelEntry] = []
    for item in payload.get("models") or []:
        raw_name = str(item.get("name", ""))
        mid = raw_name.removeprefix("models/").strip()
        if not mid or _is_non_chat_model(mid):
            continue
        methods = item.get("supportedGenerationMethods") or []
        if methods and "generateContent" not in methods:
            continue
        low = mid.lower()
        if not (low.startswith("gemini") or low.startswith("gemma")):
            continue
        ctx = int(item.get("inputTokenLimit") or 32768)
        is_gemini = low.startswith("gemini")
        supports_thinking = ("2.5" in low) or ("thinking" in low)
        entries.append(
            FreeModelEntry(
                provider="gemini",
                model_id=mid,
                display_name=str(item.get("displayName") or mid),
                context_length=ctx,
                supports_vision=is_gemini or ("gemma-3" in low and ("12b" in low or "27b" in low or "4b" in low)),
                supports_tools=is_gemini,
                supports_reasoning=supports_thinking,
            )
        )
    return entries


def _parse_ollama_local(payload: Dict[str, Any]) -> List[FreeModelEntry]:
    entries: List[FreeModelEntry] = []
    for item in payload.get("models") or []:
        mid = str(item.get("name") or item.get("model") or "").strip()
        if not mid or _is_non_chat_model(mid):
            continue
        low = mid.lower()
        entries.append(
            FreeModelEntry(
                provider="ollama-local",
                model_id=mid,
                display_name=mid,
                context_length=32768,
                supports_vision=any(k in low for k in ("vl", "vision", "llava", "minicpm-v", "gemma3")),
                supports_tools=any(k in low for k in ("qwen", "llama3", "llama-3", "mistral", "hermes", "deepseek")),
                supports_reasoning=any(k in low for k in ("r1", "qwq", "thinking", "qwen3")),
            )
        )
    return entries


def _parse_cloudflare_models(payload: Dict[str, Any]) -> List[FreeModelEntry]:
    entries: List[FreeModelEntry] = []
    for item in payload.get("result") or []:
        if not isinstance(item, dict):
            continue
        mid = str(item.get("name") or "").strip()
        if not mid or _is_non_chat_model(mid):
            continue
        low = mid.lower()
        entries.append(
            FreeModelEntry(
                provider="cloudflare",
                model_id=mid,
                display_name=mid,
                context_length=32768 if "llama-3" in low or "qwen" in low else 8192,
                supports_vision=("vision" in low or "llava" in low or "llama-3.2-11b" in low),
                supports_tools=any(k in low for k in ("llama-3.3", "llama-3.1", "llama-4", "qwen", "hermes", "mistral")),
                supports_reasoning=any(k in low for k in ("r1", "qwq", "qwen3", "reasoning")),
            )
        )
    return entries


def _parse_openai_compat_models(provider_name: str, payload: Any) -> List[FreeModelEntry]:
    entries: List[FreeModelEntry] = []
    if isinstance(payload, dict):
        raw_list = payload.get("data") or payload.get("models") or []
    else:
        raw_list = payload
    if not isinstance(raw_list, list):
        return entries

    for item in raw_list:
        if not isinstance(item, dict):
            continue
        mid = str(item.get("id") or item.get("name") or "").strip()
        if not mid or _is_non_chat_model(mid):
            continue
        if provider_name == "cohere":
            endpoints = item.get("endpoints") or []
            if endpoints and "chat" not in endpoints:
                continue
        # If OpenCode Zen or another provider includes explicit pricing, prefer free only
        pricing = item.get("pricing")
        if isinstance(pricing, dict) and pricing:
            try:
                p_in = float(pricing.get("prompt", 0) or 0)
                p_out = float(pricing.get("completion", 0) or 0)
                if (p_in > 0 or p_out > 0) and not mid.endswith(":free"):
                    continue
            except (TypeError, ValueError):
                pass

        low = mid.lower()
        ctx = int(item.get("context_window") or item.get("context_length") or 32768)
        supports_vision = any(
            k in low for k in ("vision", "-vl", "vl-", "llava", "pixtral", "neva", "llama-3.2-11b", "llama-3.2-90b", "llama-4")
        )
        supports_reasoning = any(
            k in low for k in ("r1", "qwq", "thinking", "reason", "deephermes", "gpt-oss", "qwen3")
        )
        supports_tools = any(
            k in low for k in ("hermes", "llama-3.3", "llama-3.1", "llama-4", "qwen", "mistral", "gpt-oss", "deepseek-v3", "nemotron")
        )
        entries.append(
            FreeModelEntry(
                provider=provider_name,
                model_id=mid,
                display_name=str(item.get("name") or mid),
                context_length=ctx,
                supports_vision=supports_vision,
                supports_tools=supports_tools,
                supports_reasoning=supports_reasoning,
            )
        )
    return entries


def fetch_provider_free_models(spec: ProviderSpec) -> Dict[str, Any]:
    """Fetch free models for a single provider without leaking credentials."""
    api_key = resolve_secret(spec.env_vars) if spec.env_vars else None
    if spec.requires_key and not api_key:
        return {
            "provider": spec.name,
            "status": "unconfigured",
            "models": [],
            "error": f"Missing API key ({', '.join(spec.env_vars)})",
        }

    models_url = spec.models_url
    if spec.name == "ollama-local":
        _, models_url = _resolve_ollama_local_urls()
    elif spec.name == "cloudflare":
        cf_account = resolve_secret(("CLOUDFLARE_ACCOUNT_ID",))
        if not cf_account:
            return {
                "provider": spec.name,
                "status": "unconfigured",
                "models": [],
                "error": "Missing CLOUDFLARE_ACCOUNT_ID",
            }
        models_url = models_url.replace("{account_id}", cf_account)

    headers: Dict[str, str] = {"Accept": "application/json", "User-Agent": "hermes-free-model-router/0.1"}
    if spec.auth_mode == "gemini_query" and api_key:
        sep = "&" if "?" in models_url else "?"
        models_url = f"{models_url}{sep}key={api_key}"
    elif spec.auth_mode == "bearer" and api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        payload = _http_get_json(models_url, headers=headers)
        if spec.name == "openrouter":
            raw_items = payload.get("data") or []
            models = [m for item in raw_items if (m := _parse_openrouter_model(item)) is not None]
        elif spec.name == "gemini":
            models = _parse_gemini_models(payload)
        elif spec.name == "ollama-local":
            models = _parse_ollama_local(payload)
        elif spec.name == "cloudflare":
            models = _parse_cloudflare_models(payload)
        else:
            models = _parse_openai_compat_models(spec.name, payload)

        return {
            "provider": spec.name,
            "status": "ok",
            "models": models,
            "error": None,
        }
    except urllib.error.HTTPError as exc:
        return {
            "provider": spec.name,
            "status": "error",
            "models": [],
            "error": f"HTTP {exc.code}: {exc.reason}",
        }
    except Exception as exc:
        return {
            "provider": spec.name,
            "status": "error",
            "models": [],
            "error": str(exc),
        }


def discover_all_free_models(classifier_fn=None) -> Dict[str, Any]:
    """Discover free models across all providers in parallel and persist cache."""
    provider_status: Dict[str, Dict[str, Any]] = {}
    all_models: List[FreeModelEntry] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(PROVIDER_SPECS)) as pool:
        future_map = {pool.submit(fetch_provider_free_models, spec): spec.name for spec in PROVIDER_SPECS}
        for fut in concurrent.futures.as_completed(future_map):
            res = fut.result()
            pname = res["provider"]
            models: List[FreeModelEntry] = res["models"]
            if classifier_fn is not None:
                for m in models:
                    classifier_fn(m)
            all_models.extend(models)
            provider_status[pname] = {
                "status": res["status"],
                "free_model_count": len(models),
                "error": res["error"],
            }

    catalog = {
        "updated_at": time.time(),
        "provider_status": provider_status,
        "models": [m.to_dict() for m in all_models],
    }
    cache_path = get_hermes_cache_path()
    cache_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return catalog


def load_cached_catalog(force_refresh: bool = False, ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS, classifier_fn=None) -> Dict[str, Any]:
    """Load catalog from cache if fresh, otherwise discover live."""
    cache_path = get_hermes_cache_path()
    if not force_refresh and cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            age = time.time() - float(data.get("updated_at", 0))
            if age <= ttl_seconds and isinstance(data.get("models"), list):
                return data
        except Exception:
            pass
    return discover_all_free_models(classifier_fn=classifier_fn)
