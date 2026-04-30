---
title: Meridian Electronics Support
emoji: 🛒
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: "6.0.0"
python_version: "3.11"
app_file: app.py
pinned: false
---

# Meridian Electronics Support Bot

AI-powered customer support chatbot for Meridian Electronics. Connects to an
MCP server that exposes the company's order, inventory, and customer-auth
backend, and lets a small LLM handle common support requests through a chat UI.

## Architecture

```
  Gradio UI  ->  app.py orchestration loop
                     |
                     +--  LLMClient (OpenRouter)
                     |       primary:  anthropic/claude-haiku-4.5
                     |       fallback: nvidia/nemotron-3-super-120b-a12b:free
                     |
                     +--  MCPClient (Streamable HTTP)
                              <- tool definitions
                              -> tool calls (auth, stock, orders)
```

- Single LLM provider (OpenRouter) for one billing surface and one rate-limit
  pool, with automatic fallback on 429 / 5xx.
- Stateless MCP usage: a fresh tool call per request. Auth lives inside the
  tool calls themselves, not in our session.
- All persona and guardrails in `system_prompt.py` so behaviour can be tuned
  without code changes.

## Local development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in OPENROUTER_API_KEY

# Discover what tools the MCP server exposes (run this first):
python discover.py

# Launch the chatbot:
python app.py
```

Open http://localhost:7860.

## Deployment (HuggingFace Spaces)

1. Create a new Space, SDK = Gradio, Python 3.11.
2. Push this repo to the Space's git remote.
3. In Space settings -> Variables and secrets, add:
   - `OPENROUTER_API_KEY` (secret)
   - `MCP_SERVER_URL` (variable)

The Space auto-builds and runs `app.py`.

## What's intentionally out of scope for this prototype

- Persistent conversation memory across sessions
- Customer PII handling beyond what the MCP tools already do
- Analytics / observability beyond stdout logging
- Auth on the chat UI itself (the MCP layer handles customer auth)

These would be the first additions for a production hardening pass.