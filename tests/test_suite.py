"""Sanity checks for the shipped Verdict suite file."""

from __future__ import annotations

import json
from pathlib import Path

SUITE_PATH = Path(__file__).resolve().parent.parent / "suite" / "recipe-suite.json"


def _load_suite() -> dict:
    return json.loads(SUITE_PATH.read_text(encoding="utf-8"))


def test_suite_has_unique_tasks_and_valid_smoke_tier() -> None:
    suite = _load_suite()
    task_ids = [task["id"] for task in suite["tasks"]]
    assert len(task_ids) == len(set(task_ids)) == 12
    assert set(suite["tiers"]["smoke"]).issubset(set(task_ids))
    assert len(suite["tiers"]["smoke"]) == 4
    for task in suite["tasks"]:
        assert task.get("message") or task.get("turns"), task["id"]
        assert task["expected"]["checks"], task["id"]
        if "turns" in task:
            assert isinstance(task["turns"], list) and len(task["turns"]) >= 2


def test_suite_judge_rubric_handles_infeasible_requests() -> None:
    suite = _load_suite()
    judge = suite["judge"]
    assert judge["metric"] == "recipe_quality"
    assert judge["criteria"] == ["helpfulness", "accuracy"]
    prompt = judge["system_prompt"].lower()
    assert "impossible" in prompt
    assert "alternative" in prompt
