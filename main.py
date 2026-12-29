"""Recipe Agent — a small deterministic agent speaking Verdict's eval protocol.

Exposes ``POST /api/eval`` with content-negotiated transports:

- ``Accept: application/json`` -> ``{output, steps, tool_calls, latency_ms, metadata}``
- ``Accept: text/event-stream`` -> SSE ``node_start`` / ``node_complete`` /
  ``complete`` events compatible with Verdict's generic streaming agent.

No LLM calls: recipe selection is a deterministic keyword/dietary pipeline, so
it is fast, free, and reliable as a second reference agent for portability demos.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Recipe Agent", version="1.0.0")

EVAL_API_KEY = os.getenv("EVAL_API_KEY", "")

RECIPES: list[dict[str, Any]] = [
    {
        "id": "lentil-coconut-curry",
        "title": "Lentil Coconut Curry",
        "cuisine": "Indian-inspired",
        "dietary": ["vegetarian", "vegan", "gluten-free"],
        "time_minutes": 25,
        "keywords": ["curry", "lentil", "lentils", "coconut", "indian", "dinner"],
        "ingredients": [
            "red lentils",
            "coconut milk",
            "onion",
            "garlic",
            "fresh ginger",
            "baby spinach",
            "curry powder",
            "basmati rice",
        ],
        "steps": [
            "Saute the onion, garlic, and ginger until soft.",
            "Stir in curry powder, rinsed lentils, coconut milk, and 2 cups of water; simmer 18 minutes.",
            "Fold in spinach, season, and serve over basmati rice.",
        ],
    },
    {
        "id": "chickpea-spinach-pasta",
        "title": "Chickpea Spinach Pasta",
        "cuisine": "Italian",
        "dietary": ["vegetarian"],
        "time_minutes": 20,
        "keywords": ["pasta", "spaghetti", "chickpea", "spinach", "italian", "quick"],
        "ingredients": [
            "spaghetti",
            "chickpeas",
            "baby spinach",
            "garlic",
            "olive oil",
            "lemon",
            "parmesan",
        ],
        "steps": [
            "Boil the pasta in salted water until al dente.",
            "Saute garlic and chickpeas in olive oil for 4 minutes.",
            "Toss in spinach and pasta with lemon zest, pasta water, and parmesan.",
        ],
    },
    {
        "id": "black-bean-tacos",
        "title": "Black Bean Tacos",
        "cuisine": "Mexican",
        "dietary": ["vegetarian", "vegan", "gluten-free"],
        "time_minutes": 15,
        "keywords": ["taco", "tacos", "mexican", "beans", "black bean", "quick"],
        "ingredients": [
            "corn tortillas",
            "black beans",
            "red cabbage",
            "avocado",
            "lime",
            "cilantro",
            "cumin",
            "salsa",
        ],
        "steps": [
            "Warm the black beans with cumin and a splash of water.",
            "Char the corn tortillas in a dry skillet.",
            "Fill tortillas with beans, cabbage slaw, avocado, cilantro, and lime.",
        ],
    },
    {
        "id": "berry-overnight-oats",
        "title": "Berry Overnight Oats",
        "cuisine": "Breakfast",
        "dietary": ["vegetarian"],
        "time_minutes": 5,
        "keywords": ["breakfast", "oats", "overnight", "berry", "berries", "morning"],
        "ingredients": [
            "rolled oats",
            "milk",
            "chia seeds",
            "mixed berries",
            "honey",
            "vanilla",
            "greek yogurt",
        ],
        "steps": [
            "Combine oats, milk, chia seeds, honey, vanilla, and yogurt in a jar.",
            "Refrigerate overnight until thick and creamy.",
            "Top with mixed berries before serving.",
        ],
    },
    {
        "id": "miso-glazed-salmon",
        "title": "Miso Glazed Salmon",
        "cuisine": "Japanese",
        "dietary": ["gluten-free"],
        "time_minutes": 18,
        "keywords": ["salmon", "fish", "seafood", "miso", "japanese", "quick", "dinner"],
        "ingredients": [
            "salmon fillets",
            "white miso",
            "rice vinegar",
            "tamari",
            "fresh ginger",
            "scallions",
            "sesame seeds",
        ],
        "steps": [
            "Whisk miso, rice vinegar, tamari, and ginger into a glaze.",
            "Coat the salmon and roast at 400F for 10 minutes.",
            "Finish with scallions and sesame seeds; serve with steamed rice.",
        ],
    },
    {
        "id": "chocolate-mug-cake",
        "title": "Chocolate Mug Cake",
        "cuisine": "Dessert",
        "dietary": ["vegetarian"],
        "time_minutes": 5,
        "keywords": ["dessert", "chocolate", "cake", "sweet", "mug", "quick"],
        "ingredients": [
            "all-purpose flour",
            "cocoa powder",
            "sugar",
            "milk",
            "neutral oil",
            "baking powder",
            "chocolate chips",
        ],
        "steps": [
            "Whisk flour, cocoa, sugar, and baking powder in a mug.",
            "Stir in milk and oil until smooth; top with chocolate chips.",
            "Microwave on high for 70 seconds and let cool for 1 minute.",
        ],
    },
]


class EvalRequest(BaseModel):
    task_id: str | None = None
    input: dict[str, Any] = Field(default_factory=dict)
    expected: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def _messages(payload: EvalRequest) -> list[str]:
    raw = payload.input or {}
    turns = raw.get("turns")
    if isinstance(turns, list) and turns:
        messages = [str(item).strip() for item in turns if str(item).strip()]
    else:
        messages = [str(raw.get("message") or raw.get("prompt") or "").strip()]
    if not messages or not any(messages):
        raise ValueError("Eval request needs input.message or input.turns.")
    return messages


def _parse_constraints(text: str) -> dict[str, Any]:
    lowered = text.lower()
    dietary: set[str] = set()
    if "vegan" in lowered:
        dietary.add("vegan")
    if "vegetarian" in lowered or "veggie" in lowered:
        dietary.add("vegetarian")
    if "gluten-free" in lowered or "gluten free" in lowered:
        dietary.add("gluten-free")

    max_minutes: int | None = None
    match = re.search(r"(?:under|within|less than|max|in)\s+(\d+)\s*(?:min|mins|minutes)", lowered)
    if match:
        max_minutes = int(match.group(1))
    elif re.search(r"\bquick\b|\bfast\b", lowered):
        max_minutes = 20

    servings = 2
    serve_match = re.search(r"(?:for|serves|serving)\s+(\d+)", lowered)
    if serve_match:
        servings = max(1, min(12, int(serve_match.group(1))))
    return {
        "dietary": sorted(dietary),
        "max_minutes": max_minutes,
        "servings": servings,
        "lowered": lowered,
    }


def _select_recipe(constraints: dict[str, Any]) -> dict[str, Any]:
    lowered = constraints["lowered"]
    required = set(constraints["dietary"])
    if "vegetarian" in required:
        required.add("vegetarian")
    candidates = [
        recipe for recipe in RECIPES if required.issubset(set(recipe["dietary"]))
    ] or list(RECIPES)

    max_minutes = constraints["max_minutes"]
    if max_minutes is not None:
        within = [recipe for recipe in candidates if recipe["time_minutes"] <= max_minutes]
        if within:
            candidates = within

    def score(recipe: dict[str, Any]) -> tuple[int, int]:
        keyword_hits = sum(1 for keyword in recipe["keywords"] if keyword in lowered)
        return keyword_hits, -recipe["time_minutes"]

    best = max(candidates, key=score)
    return best


def _recipe_output(recipe: dict[str, Any], constraints: dict[str, Any]) -> dict[str, Any]:
    servings = constraints["servings"]
    answer = (
        f"{recipe['title']} is a {recipe['time_minutes']}-minute {recipe['cuisine']} recipe "
        f"for {servings}, suitable for {', '.join(recipe['dietary'])} diets. "
        f"Key ingredients: {', '.join(recipe['ingredients'][:5])}. "
        + " ".join(recipe["steps"])
    )
    return {
        "title": recipe["title"],
        "cuisine": recipe["cuisine"],
        "dietary": list(recipe["dietary"]),
        "time_minutes": recipe["time_minutes"],
        "servings": servings,
        "ingredients": list(recipe["ingredients"]),
        "steps": list(recipe["steps"]),
        "answer": answer,
    }


def _build_result(payload: EvalRequest) -> dict[str, Any]:
    messages = _messages(payload)
    started = time.perf_counter()
    combined = "\n".join(messages)
    constraints = _parse_constraints(combined)
    recipe = _select_recipe(constraints)
    output = _recipe_output(recipe, constraints)
    events = [
        {"event": "node_start", "node": "parse_request", "_elapsed_ms": 0},
        {
            "event": "node_complete",
            "node": "parse_request",
            "_elapsed_ms": 1,
            "dietary": constraints["dietary"],
            "max_minutes": constraints["max_minutes"],
            "servings": constraints["servings"],
        },
        {"event": "node_start", "node": "select_recipe", "_elapsed_ms": 1},
        {
            "event": "node_complete",
            "node": "select_recipe",
            "_elapsed_ms": 2,
            "recipe_id": recipe["id"],
        },
        {"event": "node_start", "node": "format_answer", "_elapsed_ms": 2},
        {"event": "node_complete", "node": "format_answer", "_elapsed_ms": 3},
    ]
    steps = [
        {"name": "parse_request", "status": "ok", "started_at": 0.0, "finished_at": 0.001, "metadata": {"dietary": constraints["dietary"], "max_minutes": constraints["max_minutes"], "servings": constraints["servings"]}},
        {"name": "select_recipe", "status": "ok", "started_at": 0.001, "finished_at": 0.002, "metadata": {"recipe_id": recipe["id"]}},
        {"name": "format_answer", "status": "ok", "started_at": 0.002, "finished_at": 0.003},
    ]
    latency_ms = max(1, int((time.perf_counter() - started) * 1000))
    metadata = {
        "agent": "recipe-agent",
        "recipe_id": recipe["id"],
        "requested_dietary": constraints["dietary"],
        "max_minutes": constraints["max_minutes"],
        "turns": len(messages),
    }
    return {
        "output": output,
        "steps": steps,
        "events": events,
        "latency_ms": latency_ms,
        "metadata": metadata,
    }


async def _sse_generator(result: dict[str, Any]):
    for event in result["events"]:
        await asyncio.sleep(0.01)
        yield f"data: {json.dumps(event)}\n\n"
    complete = {
        "event": "complete",
        "result": {
            "output": result["output"],
            "latency_ms": result["latency_ms"],
            "metadata": result["metadata"],
        },
    }
    yield f"data: {json.dumps(complete)}\n\n"


def _check_auth(x_eval_key: str | None) -> None:
    if not EVAL_API_KEY:
        return
    if not x_eval_key or x_eval_key != EVAL_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Eval-Key.")


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "agent": "recipe-agent", "recipes": len(RECIPES)}


@app.post("/api/eval")
async def evaluate(
    payload: EvalRequest,
    request: Request,
    x_eval_key: str | None = Header(default=None, alias="X-Eval-Key"),
):
    _check_auth(x_eval_key)
    try:
        result = _build_result(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    wants_stream = "text/event-stream" in request.headers.get("accept", "").lower()
    if wants_stream:
        return StreamingResponse(
            _sse_generator(result),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    return {
        "output": result["output"],
        "steps": result["steps"],
        "tool_calls": [],
        "latency_ms": result["latency_ms"],
        "metadata": result["metadata"],
    }
