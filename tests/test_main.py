"""Tests for the Recipe Agent eval protocol (LLM pipeline + deterministic fallback)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

import main
from main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def _deterministic_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the deterministic-mode tests network-free by default."""
    monkeypatch.setenv("RECIPE_MODE", "deterministic")


def _parse_reply(**overrides: Any) -> dict[str, Any]:
    payload = {
        "dietary": ["vegetarian", "vegan", "gluten-free"],
        "max_minutes": None,
        "servings": 2,
        "meal_type": "dinner",
        "cuisine": None,
        "key_ingredients": ["lentils", "coconut milk"],
        "feasibility_note": "",
    }
    payload.update(overrides)
    return payload


def _recipe_reply(**overrides: Any) -> dict[str, Any]:
    payload = {
        "feasible": True,
        "title": "Lentil Coconut Curry",
        "cuisine": "Indian-inspired",
        "dietary": ["vegan", "vegetarian", "gluten-free"],
        "time_minutes": 25,
        "servings": 2,
        "ingredients": [
            "1 cup red lentils",
            "1 can coconut milk",
            "1 onion",
            "3 garlic cloves",
            "1 tbsp curry powder",
            "2 cups spinach",
        ],
        "steps": [
            "Saute onion and garlic.",
            "Add lentils, coconut milk, and curry powder; simmer 18 minutes.",
            "Fold in spinach and serve.",
        ],
        "answer": (
            "Lentil Coconut Curry is a 25-minute Indian-inspired vegan, vegetarian, "
            "gluten-free dinner for 2 made with red lentils, coconut milk, onion, garlic, "
            "and curry powder. Simmer everything together, fold in spinach, and serve."
        ),
    }
    payload.update(overrides)
    return payload


def _install_fake_llm(
    monkeypatch: pytest.MonkeyPatch,
    *,
    parse_reply: dict[str, Any] | None = None,
    recipe_reply: dict[str, Any] | None = None,
    first_invalid: bool = False,
) -> list[list[dict[str, str]]]:
    calls: list[list[dict[str, str]]] = []
    state = {"calls": 0}

    async def fake_call_llm(
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 900,
    ) -> tuple[str, dict[str, Any]]:
        calls.append(messages)
        state["calls"] += 1
        if first_invalid and state["calls"] == 1:
            return "not json at all", {"prompt_tokens": 10, "completion_tokens": 4}
        if "extract structured cooking constraints" in messages[0]["content"]:
            payload = parse_reply if parse_reply is not None else _parse_reply()
        else:
            payload = recipe_reply if recipe_reply is not None else _recipe_reply()
        return (
            json.dumps(payload),
            {"prompt_tokens": 100, "completion_tokens": 50},
        )

    monkeypatch.setattr(main, "_call_llm", fake_call_llm)
    return calls


# ---------------------------------------------------------------------------
# Deterministic fallback mode (protocol contract, no network)
# ---------------------------------------------------------------------------


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["agent"] == "recipe-agent"
    assert payload["mode"] == "deterministic"
    assert payload["llm_configured"] is False


def test_deterministic_json_eval_returns_structured_recipe() -> None:
    response = client.post(
        "/api/eval",
        json={"input": {"message": "Make vegan gluten-free tacos for 3."}},
        headers={"Accept": "application/json"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    output = payload["output"]
    assert output["title"] == "Black Bean Tacos"
    assert {"vegan", "gluten-free"}.issubset(set(output["dietary"]))
    assert output["servings"] == 3
    assert output["time_minutes"] == 15
    assert len(output["ingredients"]) >= 5
    assert len(output["steps"]) >= 3
    assert len(output["answer"]) >= 40
    assert [step["name"] for step in payload["steps"]] == [
        "parse_request",
        "generate_recipe",
        "format_answer",
    ]
    assert payload["metadata"]["recipe_id"] == "black-bean-tacos"
    assert payload["metadata"]["mode"] == "deterministic"
    assert payload["metadata"]["turns"] == 1
    assert payload["metadata"]["llm_calls"] == 0


def test_deterministic_sse_eval_streams_node_events_and_complete() -> None:
    response = client.post(
        "/api/eval",
        json={"input": {"message": "Give me a quick gluten-free salmon dinner under 20 minutes for 2."}},
        headers={"Accept": "text/event-stream"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(line.removeprefix("data: ").strip())
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    kinds = [event["event"] for event in events]
    assert kinds.count("node_start") == 3
    assert kinds.count("node_complete") == 3
    assert kinds[-1] == "complete"
    result = events[-1]["result"]
    assert result["output"]["title"] == "Miso Glazed Salmon"
    assert result["output"]["servings"] == 2
    assert "steps" not in result


def test_deterministic_selection_matrix() -> None:
    cases = [
        ("Plan a vegetarian dinner for 2 with lentils and coconut milk.", "Lentil Coconut Curry"),
        ("I want a quick vegetarian pasta dinner for 4.", "Chickpea Spinach Pasta"),
        ("Suggest a quick vegetarian breakfast I can prep in 5 minutes.", "Berry Overnight Oats"),
        ("I need a fast chocolate dessert for 2 people.", "Chocolate Mug Cake"),
        ("Make vegan gluten-free tacos for 3.", "Black Bean Tacos"),
    ]
    for message, expected_title in cases:
        response = client.post("/api/eval", json={"input": {"message": message}})
        assert response.status_code == 200
        assert response.json()["output"]["title"] == expected_title, message


def test_deterministic_multi_turn_input_and_metadata() -> None:
    response = client.post(
        "/api/eval",
        json={
            "input": {
                "turns": [
                    "Suggest a vegetarian dinner for 2.",
                    "Make it gluten-free and vegan.",
                ]
            }
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["output"]["title"] == "Lentil Coconut Curry"
    assert {"vegan", "gluten-free"}.issubset(set(payload["output"]["dietary"]))
    assert payload["metadata"]["turns"] == 2


def test_empty_message_is_rejected() -> None:
    response = client.post("/api/eval", json={"input": {"message": "   "}})
    assert response.status_code == 400


# ---------------------------------------------------------------------------
# LLM pipeline mode
# ---------------------------------------------------------------------------


def test_llm_pipeline_json_eval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECIPE_MODE", "llm")
    monkeypatch.setenv("RECIPE_LLM_MODEL", "test-model")
    monkeypatch.setenv("RECIPE_LLM_API_KEY", "test-key")
    calls = _install_fake_llm(monkeypatch)

    response = client.post(
        "/api/eval",
        json={"input": {"message": "Plan a vegetarian dinner for 2 with lentils and coconut milk."}},
        headers={"Accept": "application/json"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    output = payload["output"]
    assert output["title"] == "Lentil Coconut Curry"
    assert output["servings"] == 2
    assert {"vegan", "vegetarian", "gluten-free"}.issubset(set(output["dietary"]))
    assert len(output["ingredients"]) >= 5
    assert len(output["steps"]) >= 3
    assert len(output["answer"]) >= 40
    assert [step["name"] for step in payload["steps"]] == [
        "parse_request",
        "generate_recipe",
        "format_answer",
    ]
    metadata = payload["metadata"]
    assert metadata["mode"] == "llm"
    assert metadata["model"] == "test-model"
    assert metadata["feasible"] is True
    assert metadata["turns"] == 1
    assert metadata["requested_dietary"] == ["vegetarian", "vegan", "gluten-free"]
    assert metadata["llm_calls"] == 2
    assert metadata["usage"] == {"prompt_tokens": 200, "completion_tokens": 100}
    assert len(calls) == 2
    assert "Plan a vegetarian dinner" in calls[0][1]["content"]
    assert "constraints" in calls[1][1]["content"]


def test_llm_pipeline_propagates_extra_constraints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECIPE_MODE", "llm")
    calls = _install_fake_llm(
        monkeypatch,
        parse_reply=_parse_reply(
            max_minutes=10,
            max_ingredients=4,
            exclusions=["coconut"],
            equipment=["microwave"],
        ),
    )

    response = client.post(
        "/api/eval",
        json={"input": {"message": "Microwave dinner for 2 in 10 minutes, 4 ingredients, no coconut."}},
    )
    assert response.status_code == 200, response.text
    metadata = response.json()["metadata"]
    assert metadata["max_minutes"] == 10
    assert metadata["max_ingredients"] == 4
    assert metadata["exclusions"] == ["coconut"]
    assert metadata["equipment"] == ["microwave"]
    generate_prompt = calls[1][1]["content"]
    assert '"max_ingredients": 4' in generate_prompt
    assert '"exclusions": ["coconut"]' in generate_prompt
    assert '"equipment": ["microwave"]' in generate_prompt


def test_llm_pipeline_sse_eval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECIPE_MODE", "llm")
    _install_fake_llm(monkeypatch)

    response = client.post(
        "/api/eval",
        json={"input": {"message": "Make vegan gluten-free tacos for 3."}},
        headers={"Accept": "text/event-stream"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(line.removeprefix("data: ").strip())
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    kinds = [event["event"] for event in events]
    assert kinds.count("node_start") == 3
    assert kinds.count("node_complete") == 3
    assert kinds[-1] == "complete"
    result = events[-1]["result"]
    assert result["output"]["title"] == "Lentil Coconut Curry"
    assert result["metadata"]["mode"] == "llm"
    assert "steps" not in result


def test_llm_pipeline_multi_turn_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECIPE_MODE", "llm")
    calls = _install_fake_llm(monkeypatch)

    response = client.post(
        "/api/eval",
        json={
            "input": {
                "turns": [
                    "Suggest a vegetarian dinner for 2.",
                    "Make it gluten-free and vegan.",
                ]
            }
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["metadata"]["turns"] == 2
    transcript = calls[0][1]["content"]
    assert "1. User: Suggest a vegetarian dinner for 2." in transcript
    assert "2. User: Make it gluten-free and vegan." in transcript


def test_llm_pipeline_retries_invalid_json_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECIPE_MODE", "llm")
    calls = _install_fake_llm(monkeypatch, first_invalid=True)

    response = client.post(
        "/api/eval",
        json={"input": {"message": "Make vegan gluten-free tacos for 3."}},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["output"]["title"] == "Lentil Coconut Curry"
    # invalid parse reply + retry + generate = 3 LLM calls
    assert payload["metadata"]["llm_calls"] == 3
    assert len(calls) == 3
    assert "Your previous reply was invalid" in calls[1][-1]["content"]


def test_llm_pipeline_surfaces_invalid_output_after_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECIPE_MODE", "llm")

    async def always_bad(
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 900,
    ) -> tuple[str, dict[str, Any]]:
        return "still not json", {"prompt_tokens": 1, "completion_tokens": 1}

    monkeypatch.setattr(main, "_call_llm", always_bad)
    response = client.post(
        "/api/eval",
        json={"input": {"message": "Quick dinner please."}},
    )
    assert response.status_code == 502
    assert "invalid after retry" in response.json()["detail"]


def test_llm_pipeline_infeasible_request_marks_not_feasible(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECIPE_MODE", "llm")
    _install_fake_llm(
        monkeypatch,
        parse_reply=_parse_reply(
            dietary=["vegan", "gluten-free"],
            servings=2,
            key_ingredients=["salmon"],
            feasibility_note="Vegan cannot contain salmon.",
        ),
        recipe_reply=_recipe_reply(
            feasible=False,
            title="No suitable recipe",
            cuisine="None",
            dietary=["vegan", "gluten-free"],
            time_minutes=0,
            servings=2,
            ingredients=[],
            steps=[],
            answer=(
                "No recipe can be both vegan and contain salmon, because salmon is fish. "
                "Try miso-glazed tofu with gluten-free tamari as a vegan, gluten-free alternative."
            ),
        ),
    )

    response = client.post(
        "/api/eval",
        json={"input": {"message": "Make me a vegan, gluten-free salmon dinner for 2 in 15 minutes."}},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["metadata"]["feasible"] is False
    assert payload["output"]["title"] == "No suitable recipe"
    assert payload["output"]["ingredients"] == []
    assert "salmon" in payload["output"]["answer"].lower()


def test_llm_pipeline_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECIPE_MODE", "llm")
    monkeypatch.delenv("RECIPE_LLM_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    response = client.post(
        "/api/eval",
        json={"input": {"message": "Make vegan gluten-free tacos for 3."}},
    )
    assert response.status_code == 503
    assert "RECIPE_LLM_API_KEY" in response.json()["detail"]
