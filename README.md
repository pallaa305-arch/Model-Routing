# Model-Routing (`free_model_router`)

**A Capability-Based Free-Model Discovery & Smart Routing Plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent).**

---

## What Is This?

When you connect multiple AI model providers to Hermes Agent, manually switching models for different tasks (coding vs. reasoning vs. vision vs. casual chat) wastes time, burns tokens, and hits per-provider rate limits (`429`) quickly.

**Model-Routing (`free_model_router`)** solves this by acting as a **zero-dependency Hermes plugin** that:
1. **Discovers free-tier models** in parallel across all your configured providers.
2. **Scores and categorizes** each model by capability (`coding`, `reasoning`, `thinking`, `tool_calling`, `agentic`, `vision`, `writing`, `chat`).
3. **Routes each prompt smartly** — using **1 model** for single-capability requests (to minimize token usage and latency) or a **multi-model pipeline** when a single prompt requires multiple specialized capabilities (e.g., `vision` → `thinking` → `coding` / `tool_calling`).
4. **Automatically falls back** across providers on `429` rate limits or `5xx` errors with a 90-second cooldown per failing model.

---

## Supported Providers

| Provider | Env Variable(s) | Free-Model Handling |
|---|---|---|
| **Nous Research** | `NOUS_API_KEY` | Discovers Hermes/DeepHermes models via `/v1/models` |
| **OpenRouter** | `OPENROUTER_API_KEY` | Filters strictly to `$0` / `:free` models using live pricing & capability metadata |
| **Groq** | `GROQ_API_KEY` | Discovers Groq developer free-tier chat/coding/vision models |
| **Google Gemini** | `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Discovers Gemini & Gemma `generateContent` models via OpenAI-compatible endpoint |
| **NVIDIA NIM** | `NVIDIA_API_KEY` | Discovers NVIDIA NIM developer-credit/free endpoints |
| **Hugging Face** | `HF_TOKEN` / `HUGGINGFACE_API_KEY` | Discovers Hugging Face Inference Router models |
| **OpenCode Zen** | `OPENCODE_ZEN_API_KEY` / `OPENCODE_API_KEY` | Discovers OpenCode Zen free-tier models |
| **Ollama (Local)** | *(none required; optional `OLLAMA_BASE_URL`)* | Discovers locally running Ollama models at `http://localhost:11434` |
| **Ollama (Cloud)** | `OLLAMA_API_KEY` | Discovers Ollama Cloud models at `https://ollama.com/v1` |

---

## How It Works

```
User Prompt (+ optional image_source / tools)
        │
        ▼
[1. Zero-LLM Heuristic Intent Detector]
   Detects needed capabilities:
   - Single need (e.g. "chat" or "coding") ──► 1 best free model (low tokens)
   - Multi-need  (e.g. image + think + code) ─► Staged Pipeline:
        Stage 1: Vision Model  ──► concise visual facts
        Stage 2: Thinking Model ─► concise technical plan
        Stage 3: Coding/Tool Model ──► final answer / tool calls
        │
        ▼
[2. Cross-Provider Fallback & Cooldown]
   If HTTP 429 / 5xx / timeout:
   - Marks (provider, model_id) in 90s cooldown
   - Immediately retries on next highest-ranked provider
```

### Exposed Hermes Tools

1. **`free_models_refresh`**
   - Queries all configured providers in parallel, filters out non-chat models (embeddings, TTS, Whisper, image/music generation), scores each free model by capability, and caches the catalog for 6 hours at `<HERMES_HOME>/cache/free_model_router/catalog.json`.
2. **`free_model_route`**
   - Executes a prompt using either a single best free model or a multi-stage pipeline.
   - Parameters: `prompt` (required), `capabilities` (optional list/CSV), `system_prompt`, `image_source` (URL or local file path), `tools` (OpenAI-format schemas), `max_tokens`, `temperature`, `force_refresh`.
3. **`free_model_status`**
   - Reports total cached free models, per-provider discovery status, active rate-limit cooldowns, and top-ranked models for any requested capability.

---

## Installation (Hermes Agent)

1. Copy this directory into your active Hermes profile's `plugins/` folder:
   - **Windows (example profile):**
     `%LOCALAPPDATA%\hermes\profiles\<your-profile>\plugins\free_model_router\`
   - **Default / Linux / macOS:**
     `~/.hermes/plugins/free_model_router/`

2. Enable the plugin in your active profile's `config.yaml`:
   ```yaml
   plugins:
     enabled:
       - free_model_router
   ```

3. Add your provider API keys to your active profile's `.env` file (only add the providers you use — unconfigured providers are skipped automatically):
   ```env
   OPENROUTER_API_KEY=...
   GROQ_API_KEY=...
   GEMINI_API_KEY=...
   NVIDIA_API_KEY=...
   HF_TOKEN=...
   NOUS_API_KEY=...
   OPENCODE_ZEN_API_KEY=...
   OLLAMA_API_KEY=...
   ```

4. Restart Hermes and run `free_models_refresh` to populate the catalog.

---

## Running Unit Tests

```powershell
$env:PYTHONPATH="<path-to-hermes-agent>;<parent-dir-of-Model-Routing>"
python -m unittest discover -s . -p "test_*.py" -v
```
