# Recipe Agent

A small LLM-backed recipe agent that speaks **Verdict's generic eval protocol** — a second reference agent proving that the eval harness is agent-agnostic.

**Live Verdict workspace:** https://verdict-workbench.vercel.app/agents/recipe-agent

- **LLM pipeline (default):** `parse_request` extracts structured constraints from the conversation (dietary tags, time and serving bounds, ingredient caps, exclusions/allergens, equipment, multi-turn refinements), `generate_recipe` produces a structured recipe in JSON mode, and `format_answer` normalizes the output in code. It uses an OpenAI-compatible chat API (DeepSeek by default) with two LLM calls per request and no recipe database.
- **Honest feasibility handling:** impossible or contradictory requests (e.g. vegan salmon, vegan chicken) and unintelligible requests are flagged `feasible=false` with an explanation and a closest compliant alternative instead of fabricated compliance.
- **Deterministic fallback:** set `RECIPE_MODE=deterministic` for the original keyword/dietary lookup over a small static recipe table. No network calls; used by CI to test the protocol without an API key.
- `POST /api/eval` supports **both** transports via content negotiation:
  - `Accept: application/json` → `{output, steps, tool_calls, latency_ms, metadata}`
  - `Accept: text/event-stream` → `node_start` / `node_complete` / `complete` SSE events
- Emits trace steps (`parse_request`, `generate_recipe`, `format_answer`) with timing, structured recipe output (`title`, `cuisine`, `dietary`, `time_minutes`, `servings`, `ingredients`, `steps`, `answer`), and request metadata (`mode`, `model`, `turns`, `feasible`, `max_minutes`, `requested_dietary`, `llm_calls`, token `usage`).
- Optional static auth: set `EVAL_API_KEY` and send `X-Eval-Key`; open when unset.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `RECIPE_MODE` | `llm` | `llm` (DeepSeek/OpenAI-compatible pipeline) or `deterministic` (offline lookup) |
| `RECIPE_LLM_API_KEY` | — | Provider API key (falls back to `DEEPSEEK_API_KEY`) |
| `RECIPE_LLM_BASE_URL` | `https://api.deepseek.com` | OpenAI-compatible base URL |
| `RECIPE_LLM_MODEL` | `deepseek-chat` | Chat model name |
| `EVAL_API_KEY` | — | Optional eval-protocol auth key (`X-Eval-Key`) |

See `.env.example`. Never commit real keys.

## Run locally

```bash
pip install -r requirements.txt
set RECIPE_LLM_API_KEY=your-key-here        # PowerShell: $env:RECIPE_LLM_API_KEY="..."
uvicorn main:app --host 127.0.0.1 --port 8001
```

For an offline run with no API key: set `RECIPE_MODE=deterministic` before starting.

```bash
curl -s http://127.0.0.1:8001/api/eval \
  -H "Content-Type: application/json" \
  -d '{"input":{"message":"Make vegan gluten-free tacos for 3."}}'
```

## Evaluate with Verdict

- **Public workspace:** https://verdict-workbench.vercel.app/agents/recipe-agent — overview, tasks, runs, compare, batch, and judge scores are public.
- **Manage it:** on the workspace, click **Owner Token** and paste this agent's owner token (kept privately by the owner, never committed) to unlock Edit/Delete, suite import, batches, and judge scoring.
- **Connect a new instance:** open https://verdict-workbench.vercel.app/#connect → **Publish Agent**
  - URL: `https://recipe-agent-ps8r.onrender.com/api/eval` (or your own deployment / local `/api/eval`)
  - Response mode: **SSE stream** (or JSON)
  - Auth header: `X-Eval-Key`, scheme blank, API key: your `EVAL_API_KEY` if set
  - Publishing returns a one-time owner token for the new agent.
- **Suite file:** [`suite/recipe-suite.json`](suite/recipe-suite.json) — 20 tasks (7 core requests, 3 multi-turn state tests, 3 constraint/allergen probes, 2 nutrition-accuracy probes, 4 adversarial feasibility/unintelligible cases, 1 unfamiliar-cuisine generalization case), smoke tier of 4, constraint-based declarative checks + `recipe_quality` judge rubric. Import it from the workspace **Tasks** tab (re-importing the same suite name replaces it).
- Run a task live in **Run & Inspect**, or run the smoke/full tier as a batch.
- **Deploying on Render:** `render.yaml` declares `RECIPE_LLM_API_KEY` with `sync: false` — set it in the Render dashboard (DeepSeek key) before/after the first deploy; `RECIPE_MODE`, base URL, and model have defaults in the blueprint.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Tests default to deterministic mode and mock the LLM for pipeline tests, so CI needs no API key or network.
