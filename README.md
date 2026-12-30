# Recipe Agent

A tiny deterministic recipe agent that speaks **Verdict's generic eval protocol** — a reference agent proving that the eval harness is agent-agnostic.

**Live Verdict workspace:** https://verdict-workbench.vercel.app/agents/recipe-agent

- No LLM calls: recipe selection is a deterministic dietary/time/keyword pipeline (fast, free, reliable).
- `POST /api/eval` supports **both** transports via content negotiation:
  - `Accept: application/json` → `{output, steps, tool_calls, latency_ms, metadata}`
  - `Accept: text/event-stream` → `node_start` / `node_complete` / `complete` SSE events
- Emits trace steps (`parse_request`, `select_recipe`, `format_answer`), structured recipe output (`title`, `cuisine`, `dietary`, `time_minutes`, `servings`, `ingredients`, `steps`, `answer`), and request metadata (`turns`, `max_minutes`, `requested_dietary`).
- Optional static auth: set `EVAL_API_KEY` and send `X-Eval-Key`; open when unset.

## Run locally

```bash
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8001
```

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
- **Suite file:** [`suite/recipe-suite.json`](suite/recipe-suite.json) — 8 tasks, smoke tier of 4, declarative checks + `recipe_quality` judge rubric. Import it from the workspace **Tasks** tab.
- Run a task live in **Run & Inspect**, or run the smoke/full tier as a batch.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```
