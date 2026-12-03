# Model-Routing (`free_model_router`)

**A Capability-Based Free-Model Discovery & Smart Routing Plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent).**

---

## What Is This?

When you connect multiple AI model providers to Hermes Agent, manually switching models for different tasks (coding vs. reasoning vs. vision vs. casual chat) wastes time, burns tokens, and hits per-provider rate limits (`429`) quickly.

**Model-Routing (`free_model_router`)** is a **zero-dependency Hermes plugin** that:
1. **Discovers free-tier models** in parallel across all your configured providers and caches them for 6 hours.
2. **Scores and categorizes** each model by capability (`coding`, `reasoning`, `thinking`, `tool_calling`, `agentic`, `vision`, `writing`, `chat`).
3. **Runs automatically in every session and turn** via Hermes hooks (`on_session_start`, `pre_llm_call`, and a session system-prompt policy) — adding **0 extra tokens** on casual chat and routing specialized/multi-step prompts automatically.
4. **Uses 1 model vs. a multi-model pipeline**:
   - Single-capability tasks use **1 best free model** to save tokens.
   - Multi-capability prompts (e.g., `vision` + `thinking` + `coding` / `tool_calling`) run a **staged pipeline** so each specialized model handles only its part.
5. **Automatically cools down & falls back across providers**:
   - `429` / `502` / `503` / `504` → **90-second cooldown** + immediate fallback to the next best provider.
   - `401` / `402` / `403` or empty/null responses → **1-hour cooldown** + immediate fallback (up to 8 attempts).

---

## Supported Providers (14 Endpoints)

| Provider | Env Variable(s) | Notes |
|---|---|---|
| **Nous Research** | `NOUS_API_KEY` | Discovers Nous `:free` models & automatically includes required Portal `tags` (`product=` + `user=`) |
| **Google Gemini** | `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Discovers Gemini (`2.5-pro`, `2.5-flash`, `2.5-flash-lite`) & Gemma `generateContent` models |
| **Groq** | `GROQ_API_KEY` | Discovers Groq developer free-tier models |
| **NVIDIA NIM** | `NVIDIA_API_KEY` | Discovers NVIDIA NIM developer-credit/free endpoints |
| **Cohere** | `COHERE_API_KEY` | Discovers Cohere `chat` models via OpenAI-compatible endpoint |
| **Cloudflare Workers AI** | `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` | Discovers `@cf/*` Workers AI Text Generation models (10,000 Neurons/day free tier) |
| **OpenRouter** | `OPENROUTER_API_KEY` | Filters strictly to `$0` / `:free` models using live pricing & capability metadata |
| **OpenCode Zen** | `OPENCODE_ZEN_API_KEY` / `OPENCODE_API_KEY` | Discovers OpenCode Zen free-tier models |
| **Ollama (Local)** | *(none required; optional `OLLAMA_BASE_URL`)* | Discovers locally running Ollama models at `http://localhost:11434` (100% free & unlimited) |
| **Ollama (Cloud)** | `OLLAMA_API_KEY` | Discovers Ollama Cloud models at `https://ollama.com/v1` |
| **Hugging Face** | `HF_TOKEN` / `HUGGINGFACE_API_KEY` | Discovers Hugging Face Inference Router models |
| **Mistral AI** | `MISTRAL_API_KEY` | Discovers Mistral models via `/v1/models` |
| **SiliconFlow** | `SILICONFLOW_API_KEY` | Discovers SiliconFlow models via `https://api.siliconflow.com/v1` |
| **GitHub Models** | `GITHUB_TOKEN` | Configured for `https://models.github.ai` |

---

## How It Works

```
User Prompt (+ optional image_source / tools)
        │
        ▼
[1. Zero-LLM Heuristic Intent Detector (pre_llm_call hook)]
   - Casual chat ("Hi") ──► 0 extra tokens, Hermes replies directly
   - Single need (e.g. "coding") ──► 1 best free model
   - Multi-need (e.g. image + think + code) ──► Staged Pipeline:
        Stage 1: Vision Model      ──► concise visual facts
        Stage 2: Thinking Model    ──► concise technical plan
        Stage 3: Coding/Tool Model ──► final answer / tool calls
        │
        ▼
[2. Cross-Provider Fallback & Cooldown]
   - HTTP 429 / 5xx / timeout ──► 90s cooldown + retry next provider
   - HTTP 401 / 402 / 403     ──► 1h cooldown + retry next provider
```

### Exposed Hermes Tools & Hooks

* **Tools:**
  1. `free_models_refresh` — Parallel live discovery across all configured providers, filtering out non-chat models (embeddings, TTS, Whisper, image/music generation) and caching to `<HERMES_HOME>/cache/free_model_router/catalog.json`.
  2. `free_model_route` — Executes a prompt using either a single best free model or a multi-stage pipeline. Supports `prompt`, `capabilities`, `system_prompt`, `image_source` (URL or local file path), `tools`, `max_tokens`, `temperature`, `force_refresh`.
  3. `free_model_status` — Shows cached model counts per provider, active cooldowns, and top-ranked models for any capability.
* **Automatic Hooks:**
  * `on_session_start` — Background-warms the free-model catalog cache on session startup.
  * `pre_llm_call` — Injects a compact routing hint only when specialized/multi-step capabilities are detected.
  * `free_model_router_policy` — System prompt section enabling automatic routing in every session.

---

## Installation (Hermes Agent)

1. Copy this directory into your Hermes profile's `plugins/` folder:
   - **Windows (default / profile):**
     `%LOCALAPPDATA%\hermes\plugins\free_model_router\`
     `%LOCALAPPDATA%\hermes\profiles\<your-profile>\plugins\free_model_router\`
   - **Linux / macOS:**
     `~/.hermes/plugins/free_model_router/`

2. Enable the plugin in your `config.yaml`:
   ```yaml
   plugins:
     enabled:
       - free_model_router
   ```

3. Add your provider API keys to your profile's `.env` file (only add the providers you use — unconfigured providers are skipped automatically):
   ```env
   NOUS_API_KEY=...
   GEMINI_API_KEY=...
   GROQ_API_KEY=...
   NVIDIA_API_KEY=...
   COHERE_API_KEY=...
   CLOUDFLARE_API_TOKEN=...
   CLOUDFLARE_ACCOUNT_ID=...
   OPENROUTER_API_KEY=...
   OPENCODE_ZEN_API_KEY=...
   OLLAMA_API_KEY=...
   HF_TOKEN=...
   MISTRAL_API_KEY=...
   SILICONFLOW_API_KEY=...
   GITHUB_TOKEN=...
   ```

4. Restart Hermes (or run `/restart` in gateway).

---

## Running Unit Tests

```powershell
$env:PYTHONPATH="<path-to-hermes-agent>;<parent-dir-of-Model-Routing>"
python -m unittest discover -s . -p "test_*.py" -v
```
