"""Tests for the Recipe Agent eval protocol."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["agent"] == "recipe-agent"


def test_json_eval_returns_structured_recipe() -> None:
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
        "select_recipe",
        "format_answer",
    ]
    assert payload["metadata"]["recipe_id"] == "black-bean-tacos"
    assert payload["metadata"]["turns"] == 1


def test_sse_eval_streams_node_events_and_complete() -> None:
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


def test_selection_matrix() -> None:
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


def test_multi_turn_input_and_metadata() -> None:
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
