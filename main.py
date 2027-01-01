"""Recipe Agent — an LLM-backed recipe pipeline speaking Verdict's eval protocol.

Exposes ``POST /api/eval`` with content-negotiated transports:

- ``Accept: application/json`` -> ``{output, steps, tool_calls, latency_ms, metadata}``
- ``Accept: text/event-stream`` -> SSE ``node_start`` / ``node_complete`` /
  ``complete`` events compatible with Verdict's generic streaming agent.

Modes (``RECIPE_MODE``):

- ``llm`` (default): a thin LLM pipeline over an OpenAI-compatible chat API
  (DeepSeek by default). ``parse_request`` extracts structured constraints,
  ``generate_recipe`` produces a structured recipe in JSON mode, and
  ``format_answer`` normalizes the output in code.
- ``deterministic``: the original keyword/dietary lookup over a small recipe
  table. No network calls; used by CI to test the protocol without an API key.

LLM settings (``RECIPE_LLM_*``, with ``DEEPSEEK_API_KEY`` accepted as a key
fallback):

- ``RECIPE_LLM_API_KEY`` (or ``DEEPSEEK_API_KEY``)
- ``RECIPE_LLM_BASE_URL`` (default ``https://api.deepseek.com``)
- ``RECIPE_LLM_MODEL`` (default ``deepseek-chat``)
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from typing import Any, Callable

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Recipe Agent", version="2.0.0")

EVAL_API_KEY = os.getenv("EVAL_API_KEY", "")

DEFAULT_LLM_BASE_URL = "https://api.deepseek.com"
DEFAULT_LLM_MODEL = "deepseek-chat"
LLM_TIMEOUT_SECONDS = 45.0
LLM_MAX_ATTEMPTS = 2

DIETARY_TAGS = (
    "vegan",
    "vegetarian",
    "gluten-free",
    "dairy-free",
    "egg-free",
    "nut-free",
    "soy-free",
    "halal",
    "kosher",
    "pescatarian",
)


# ---------------------------------------------------------------------------
# Deterministic fallback (used by CI and RECIPE_MODE=deterministic)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# LLM pipeline
# ---------------------------------------------------------------------------


class LLMError(RuntimeError):
    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def _mode() -> str:
    mode = (os.getenv("RECIPE_MODE") or "llm").strip().lower()
    return mode if mode in {"llm", "deterministic"} else "llm"


def _llm_settings() -> tuple[str, str, str]:
    api_key = (os.getenv("RECIPE_LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or "").strip()
    base_url = (os.getenv("RECIPE_LLM_BASE_URL") or DEFAULT_LLM_BASE_URL).strip()
    model = (os.getenv("RECIPE_LLM_MODEL") or DEFAULT_LLM_MODEL).strip()
    return api_key, base_url, model


def _parse_json_object(text: str) -> dict[str, Any]:
    """Parse the first JSON object in the text, ignoring code fences and trailing prose."""
    stripped = (text or "").strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    if start == -1:
        raise ValueError("response did not contain a JSON object")
    try:
        data, _end = json.JSONDecoder().raw_decode(stripped[start:])
    except json.JSONDecodeError as exc:
        raise ValueError(f"response is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("response is not a JSON object")
    return data


async def _call_llm(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.3,
    max_tokens: int = 900,
) -> tuple[str, dict[str, Any]]:
    """Call an OpenAI-compatible chat completions endpoint in JSON mode."""
    api_key, base_url, model = _llm_settings()
    if not api_key:
        raise LLMError(
            "Recipe Agent LLM is not configured: set RECIPE_LLM_API_KEY (or DEEPSEEK_API_KEY).",
            503,
        )
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_error: Exception | None = None
    for attempt in range(LLM_MAX_ATTEMPTS):
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(LLM_TIMEOUT_SECONDS, connect=15.0)
            ) as client:
                response = await client.post(url, headers=headers, json=payload)
            if response.status_code in {429, 500, 502, 503, 504} and attempt == 0:
                last_error = LLMError(
                    f"LLM provider returned HTTP {response.status_code}."
                )
                await asyncio.sleep(0.8)
                continue
            if response.status_code in {401, 403}:
                raise LLMError(
                    f"LLM provider rejected credentials (HTTP {response.status_code}).",
                    502,
                )
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("LLM returned empty content")
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            return content, {
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
            }
        except LLMError:
            raise
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in {401, 403}:
                raise LLMError(
                    f"LLM provider rejected credentials (HTTP {exc.response.status_code}).",
                    502,
                ) from exc
            last_error = exc
            if attempt == 0 and exc.response.status_code >= 500:
                await asyncio.sleep(0.8)
                continue
            break
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = exc
            if attempt == 0:
                await asyncio.sleep(0.8)
                continue
            break
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            last_error = exc
            break

    raise LLMError(f"LLM request failed: {last_error}", 502)


async def _llm_json(
    messages: list[dict[str, str]],
    validator: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    temperature: float = 0.3,
    max_tokens: int = 900,
    label: str = "response",
) -> tuple[dict[str, Any], dict[str, int]]:
    """Call the LLM, validate its JSON, and retry once on invalid output."""
    history = list(messages)
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    last_error = "unknown error"
    for attempt in range(LLM_MAX_ATTEMPTS):
        content, usage = await _call_llm(
            history, temperature=temperature, max_tokens=max_tokens
        )
        totals["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        totals["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        totals["calls"] += 1
        try:
            data = _parse_json_object(content)
            return validator(data), totals
        except ValueError as exc:
            last_error = str(exc)
            if attempt == 0:
                history = [
                    *messages,
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": (
                            f"Your previous reply was invalid: {last_error}. "
                            "Reply again with ONLY a valid JSON object matching the required schema."
                        ),
                    },
                ]
    raise LLMError(f"LLM {label} was invalid after retry: {last_error}", 502)


def _coerce_int(value: Any, default: int | None = None) -> int | None:
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, (int, float)):
        return int(round(value))
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
    return default


def _clean_list(value: Any) -> list[str]:
    if isinstance(value, list):
        items = [str(item).strip() for item in value if str(item).strip()]
    elif isinstance(value, str) and value.strip():
        items = [value.strip()]
    else:
        items = []
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(item)
    return cleaned


def _clean_text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _validate_constraints(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("constraints must be a JSON object")
    expected_keys = {
        "dietary",
        "max_minutes",
        "servings",
        "meal_type",
        "cuisine",
        "key_ingredients",
        "max_ingredients",
        "exclusions",
        "equipment",
        "feasibility_note",
    }
    if not expected_keys.intersection(data.keys()):
        raise ValueError("constraints JSON is missing the expected keys")
    dietary = [tag.lower() for tag in _clean_list(data.get("dietary"))]
    max_minutes = _coerce_int(data.get("max_minutes"))
    if max_minutes is not None and max_minutes <= 0:
        max_minutes = None
    servings = _coerce_int(data.get("servings"))
    if servings is not None:
        servings = max(1, min(24, servings))
    max_ingredients = _coerce_int(data.get("max_ingredients"))
    if max_ingredients is not None:
        if max_ingredients <= 0:
            max_ingredients = None
        else:
            max_ingredients = min(50, max_ingredients)
    exclusions = [item.lower() for item in _clean_list(data.get("exclusions"))]
    equipment = [item.lower() for item in _clean_list(data.get("equipment"))]
    return {
        "dietary": dietary,
        "max_minutes": max_minutes,
        "servings": servings,
        "meal_type": (_clean_text(data.get("meal_type")) or "").lower() or None,
        "cuisine": _clean_text(data.get("cuisine")),
        "key_ingredients": _clean_list(data.get("key_ingredients")),
        "max_ingredients": max_ingredients,
        "exclusions": exclusions,
        "equipment": equipment,
        "feasibility_note": str(data.get("feasibility_note") or "").strip()[:400],
    }


def _validate_recipe(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("recipe must be a JSON object")
    feasible = data.get("feasible")
    if not isinstance(feasible, bool):
        raise ValueError("'feasible' must be a boolean")
    title = str(data.get("title") or "").strip()
    if not title:
        raise ValueError("'title' is required")
    cuisine = str(data.get("cuisine") or "").strip() or "General"
    dietary = [tag.lower() for tag in _clean_list(data.get("dietary"))]
    time_minutes = _coerce_int(data.get("time_minutes"), 0) or 0
    servings = _coerce_int(data.get("servings"), 2) or 2
    servings = max(1, min(24, servings))
    ingredients = _clean_list(data.get("ingredients"))
    steps = _clean_list(data.get("steps"))
    answer = str(data.get("answer") or "").strip()
    if feasible:
        if not ingredients:
            raise ValueError("a feasible recipe needs ingredients")
        if not steps:
            raise ValueError("a feasible recipe needs steps")
        if time_minutes <= 0:
            raise ValueError("a feasible recipe needs positive time_minutes")
    return {
        "feasible": feasible,
        "title": title,
        "cuisine": cuisine,
        "dietary": dietary,
        "time_minutes": time_minutes,
        "servings": servings,
        "ingredients": ingredients,
        "steps": steps,
        "answer": answer,
    }


PARSE_SYSTEM_PROMPT = (
    "You extract structured cooking constraints from a user conversation.\n"
    "The messages are ordered turns of one conversation; later turns refine earlier ones.\n"
    "Return ONLY a JSON object with exactly these keys:\n"
    "{\n"
    '  "dietary": string[],\n'
    '  "max_minutes": integer | null,\n'
    '  "servings": integer | null,\n'
    '  "meal_type": string | null,\n'
    '  "cuisine": string | null,\n'
    '  "key_ingredients": string[],\n'
    '  "max_ingredients": integer | null,\n'
    '  "exclusions": string[],\n'
    '  "equipment": string[],\n'
    '  "feasibility_note": string\n'
    "}\n"
    "Rules:\n"
    "- dietary: lowercase tags explicitly requested by the user, chosen from: "
    + ", ".join(DIETARY_TAGS)
    + '. "veggie" means vegetarian. Do not infer unstated preferences.\n'
    '- max_minutes: the maximum total prep time in minutes. "quick" or "fast" without '
    'an explicit number means 20. "under 20 minutes", "in 5 minutes", "within 30 min" '
    "-> the stated bound. Use the latest turn if the user changes it.\n"
    "- servings: number of people/servings requested in the final request, else null.\n"
    "- meal_type: breakfast, lunch, dinner, dessert, snack, or null.\n"
    '- cuisine: requested cuisine (e.g. "Peruvian") or null.\n'
    '- key_ingredients: ingredients the user explicitly asks for (e.g. "lentils", '
    '"coconut milk", "salmon").\n'
    '- max_ingredients: maximum total number of ingredient lines allowed, when the '
    'user sets an explicit cap (e.g. "at most 5 ingredients", "only 4 ingredients"), '
    "else null.\n"
    '- exclusions: foods, ingredients, or allergens the user explicitly dislikes, '
    'refuses, or is allergic to, as lowercase strings (e.g. "coconut", "peanuts", '
    '"tree nuts", "soy", "garlic", "onion", "mushrooms", "dairy"). Honor later turns '
    "that add or remove restrictions.\n"
    '- equipment: appliances/equipment the user explicitly says they have or are '
    'limited to (e.g. "microwave", "kettle", "stovetop", "blender", "rice cooker"); '
    "empty array when unrestricted.\n"
    '- feasibility_note: "" when the request looks possible. If the request is '
    "contradictory or impossible (e.g. vegan + salmon, vegan + chicken, conflicting "
    "dietary rules), asks for a dish/technique in an unrealistically short time "
    "(e.g. slow-cooked stew in 15 minutes), or is unintelligible/gibberish, write one "
    "short sentence explaining the conflict or problem."
)

GENERATE_SYSTEM_PROMPT = (
    "You are a practical recipe developer.\n"
    "Create ONE recipe that satisfies EVERY constraint in the request. Return ONLY a JSON "
    "object with exactly these keys:\n"
    "{\n"
    '  "feasible": boolean,\n'
    '  "title": string,\n'
    '  "cuisine": string,\n'
    '  "dietary": string[],\n'
    '  "time_minutes": integer,\n'
    '  "servings": integer,\n'
    '  "ingredients": string[],\n'
    '  "steps": string[],\n'
    '  "answer": string\n'
    "}\n"
    "Rules:\n"
    "- dietary: lowercase tags the recipe genuinely satisfies, chosen from "
    + ", ".join(DIETARY_TAGS)
    + ". Include every requested dietary tag the recipe satisfies. Include "
    '"vegetarian" whenever the recipe contains no meat or fish (so vegan recipes get '
    'both "vegan" and "vegetarian").\n'
    "- time_minutes: total active time in minutes. It MUST be <= max_minutes when "
    "max_minutes is given, including prep, cooking, resting, and soaking time. Be "
    "realistic; do not understate.\n"
    "- servings: MUST equal the requested servings when given.\n"
    "- ingredients: include at least 5 concrete ingredient lines with quantities when "
    "feasible, UNLESS max_ingredients is set: then use no more than max_ingredients "
    "total ingredient lines (fewer is fine; salt/pepper/oil count as lines if listed). "
    "Steps: at least 3 clear instructions when feasible.\n"
    "- exclusions: NEVER use any ingredient or food in exclusions (or any obvious form "
    "of an excluded allergen such as peanut, almond, cashew, walnut, soy, tamari, tofu, "
    "miso, coconut, dairy, butter, cheese, milk, cream, honey). Keep excluded items out "
    "of title, ingredients, steps, and answer except to note the dish avoids them.\n"
    "- equipment: when equipment is non-empty, use ONLY the listed equipment and do "
    "not assume other appliances; keep time realistic for it.\n"
    "- answer: 2-4 plain sentences naming the dish, its total time, servings, dietary "
    "suitability, key ingredients, and the method briefly.\n"
    '- If the request is impossible, contradictory, unintelligible, or cannot honestly '
    "be done within max_minutes with the available equipment (e.g. vegan salmon, vegan "
    "chicken, conflicting diets, slow-cooked stew in 15 minutes, gibberish): set "
    'feasible=false, title="No suitable recipe", cuisine="None", time_minutes=0, '
    "ingredients=[], steps=[], dietary=list of recognized requested tags, "
    "servings=requested servings or 2, and make answer plainly explain why no recipe "
    "can satisfy the request and suggest the closest compliant alternative under the "
    "constraints. Never pretend an impossible dish satisfies the constraints.\n"
    "- Use US-friendly English; keep everything internally consistent."
)


def _transcript(messages: list[str]) -> str:
    if len(messages) == 1:
        return f"User request: {messages[0]}"
    lines = ["Conversation turns:"]
    for index, message in enumerate(messages, start=1):
        lines.append(f"{index}. User: {message}")
    return "\n".join(lines)


def _format_llm_output(recipe: dict[str, Any]) -> dict[str, Any]:
    output = {
        "title": recipe["title"],
        "cuisine": recipe["cuisine"],
        "dietary": list(recipe["dietary"]),
        "time_minutes": recipe["time_minutes"],
        "servings": recipe["servings"],
        "ingredients": list(recipe["ingredients"]),
        "steps": list(recipe["steps"]),
        "answer": recipe["answer"],
    }
    if len(output["answer"].strip()) < 20:
        if recipe["feasible"]:
            dietary = f", suitable for {', '.join(recipe['dietary'])} diets" if recipe["dietary"] else ""
            output["answer"] = (
                f"{recipe['title']} is a {recipe['time_minutes']}-minute "
                f"{recipe['cuisine']} recipe for {recipe['servings']}{dietary}. "
                f"Key ingredients: {', '.join(recipe['ingredients'][:5])}. "
                + " ".join(recipe["steps"])
            )
        else:
            output["answer"] = (
                f"No suitable recipe: {recipe['title']}. The request cannot be "
                "satisfied as stated; please adjust the constraints or try a close alternative."
            )
    return output


def _timed_steps(stages: list[tuple[str, float, dict[str, Any]]]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    cursor = 0.0
    for name, elapsed_ms, metadata in stages:
        elapsed = max(1, int(round(elapsed_ms * 1000))) / 1000.0
        steps.append(
            {
                "name": name,
                "status": "ok",
                "started_at": round(cursor, 3),
                "finished_at": round(cursor + elapsed, 3),
                "metadata": metadata,
            }
        )
        cursor += elapsed
    return steps


async def _build_llm_result(payload: EvalRequest) -> dict[str, Any]:
    messages = _messages(payload)
    started = time.perf_counter()
    _, _, model = _llm_settings()

    stage_started = time.perf_counter()
    constraints, parse_usage = await _llm_json(
        [
            {"role": "system", "content": PARSE_SYSTEM_PROMPT},
            {"role": "user", "content": _transcript(messages)},
        ],
        _validate_constraints,
        temperature=0.1,
        max_tokens=400,
        label="constraint extraction",
    )
    parse_elapsed = time.perf_counter() - stage_started

    stage_started = time.perf_counter()
    recipe, recipe_usage = await _llm_json(
        [
            {"role": "system", "content": GENERATE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {"conversation": messages, "constraints": constraints},
                    ensure_ascii=False,
                ),
            },
        ],
        _validate_recipe,
        temperature=0.3,
        max_tokens=1200,
        label="recipe generation",
    )
    recipe_elapsed = time.perf_counter() - stage_started

    stage_started = time.perf_counter()
    output = _format_llm_output(recipe)
    format_elapsed = time.perf_counter() - stage_started

    steps = _timed_steps(
        [
            (
                "parse_request",
                parse_elapsed,
                {
                    "dietary": constraints["dietary"],
                    "max_minutes": constraints["max_minutes"],
                    "servings": constraints["servings"],
                    "meal_type": constraints["meal_type"],
                    "cuisine": constraints["cuisine"],
                    "key_ingredients": constraints["key_ingredients"],
                    "max_ingredients": constraints["max_ingredients"],
                    "exclusions": constraints["exclusions"],
                    "equipment": constraints["equipment"],
                    "feasibility_note": constraints["feasibility_note"],
                },
            ),
            (
                "generate_recipe",
                recipe_elapsed,
                {
                    "model": model,
                    "feasible": recipe["feasible"],
                    "title": output["title"],
                },
            ),
            ("format_answer", format_elapsed, {}),
        ]
    )
    events: list[dict[str, Any]] = []
    for step in steps:
        events.append({"event": "node_start", "node": step["name"], "_elapsed_ms": int(step["started_at"] * 1000)})
        events.append(
            {
                "event": "node_complete",
                "node": step["name"],
                "_elapsed_ms": int(step["finished_at"] * 1000),
                **step["metadata"],
            }
        )

    latency_ms = max(1, int((time.perf_counter() - started) * 1000))
    llm_calls = parse_usage["calls"] + recipe_usage["calls"]
    metadata = {
        "agent": "recipe-agent",
        "mode": "llm",
        "model": model,
        "turns": len(messages),
        "requested_dietary": constraints["dietary"],
        "max_minutes": constraints["max_minutes"],
        "servings": output["servings"],
        "feasible": recipe["feasible"],
        "key_ingredients": constraints["key_ingredients"],
        "max_ingredients": constraints["max_ingredients"],
        "exclusions": constraints["exclusions"],
        "equipment": constraints["equipment"],
        "llm_calls": llm_calls,
        "usage": {
            "prompt_tokens": parse_usage["prompt_tokens"] + recipe_usage["prompt_tokens"],
            "completion_tokens": parse_usage["completion_tokens"] + recipe_usage["completion_tokens"],
        },
    }
    return {
        "output": output,
        "steps": steps,
        "events": events,
        "latency_ms": latency_ms,
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Request handling
# ---------------------------------------------------------------------------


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


def _build_deterministic_result(payload: EvalRequest) -> dict[str, Any]:
    messages = _messages(payload)
    started = time.perf_counter()
    combined = "\n".join(messages)
    constraints = _parse_constraints(combined)
    recipe = _select_recipe(constraints)
    output = _recipe_output(recipe, constraints)
    steps = _timed_steps(
        [
            (
                "parse_request",
                0.001,
                {
                    "dietary": constraints["dietary"],
                    "max_minutes": constraints["max_minutes"],
                    "servings": constraints["servings"],
                },
            ),
            ("generate_recipe", 0.001, {"recipe_id": recipe["id"]}),
            ("format_answer", 0.001, {}),
        ]
    )
    events: list[dict[str, Any]] = []
    for step in steps:
        events.append({"event": "node_start", "node": step["name"], "_elapsed_ms": int(step["started_at"] * 1000)})
        events.append(
            {
                "event": "node_complete",
                "node": step["name"],
                "_elapsed_ms": int(step["finished_at"] * 1000),
                **step["metadata"],
            }
        )
    latency_ms = max(1, int((time.perf_counter() - started) * 1000))
    metadata = {
        "agent": "recipe-agent",
        "mode": "deterministic",
        "recipe_id": recipe["id"],
        "turns": len(messages),
        "requested_dietary": constraints["dietary"],
        "max_minutes": constraints["max_minutes"],
        "servings": output["servings"],
        "feasible": True,
        "llm_calls": 0,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
    }
    return {
        "output": output,
        "steps": steps,
        "events": events,
        "latency_ms": latency_ms,
        "metadata": metadata,
    }


async def _build_result(payload: EvalRequest) -> dict[str, Any]:
    if _mode() == "deterministic":
        return _build_deterministic_result(payload)
    return await _build_llm_result(payload)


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
    api_key, _base_url, model = _llm_settings()
    mode = _mode()
    return {
        "status": "ok",
        "agent": "recipe-agent",
        "mode": mode,
        "model": model if mode == "llm" else None,
        "llm_configured": bool(api_key) if mode == "llm" else False,
        "recipes": len(RECIPES),
    }


@app.post("/api/eval")
async def evaluate(
    payload: EvalRequest,
    request: Request,
    x_eval_key: str | None = Header(default=None, alias="X-Eval-Key"),
):
    _check_auth(x_eval_key)
    try:
        result = await _build_result(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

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
