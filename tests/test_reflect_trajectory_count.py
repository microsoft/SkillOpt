"""The trajectory count in the analyst prompt matches the trajectories it shows.

``run_error_analyst_minibatch`` and ``run_success_analyst_minibatch`` wrote
``## ... Trajectories (N total)`` with N equal to the number of items. An item
with no ``conversation.json``, or an empty conversation, is skipped when the
prompt is built, so the analyst was told it had more evidence than it received.
The header now counts only the trajectories that are shown.
"""

from __future__ import annotations

import json

import pytest

from skillopt.gradient import reflect as rf


@pytest.fixture
def captured(monkeypatch):
    prompts: list[str] = []

    def fake_chat(**kwargs):
        prompts.append(kwargs.get("user", ""))
        return '{"patch": {"reasoning": "r", "edits": []}}', {}

    monkeypatch.setattr(rf, "chat_optimizer", fake_chat)
    return prompts


def _write_conversation(pred, task_id, conversation):
    task_dir = pred / task_id
    task_dir.mkdir(parents=True)
    (task_dir / "conversation.json").write_text(json.dumps(conversation))


def _header(prompt, title):
    return [line for line in prompt.splitlines() if line.startswith(f"## {title}")]


def test_failed_header_counts_only_shown_trajectories(captured, tmp_path):
    pred = tmp_path / "predictions"
    _write_conversation(pred, "q1", [{"type": "message", "content": "wrong answer 7"}])
    (pred / "q2").mkdir()  # no conversation.json: the rollout wrote nothing
    items = [
        {"id": "q1", "task_description": "What is revenue?", "hard": 0.0, "fail_reason": "wrong answer"},
        {"id": "q2", "task_description": "What is debt?", "hard": 0.0, "fail_reason": "agent-error"},
    ]

    rf.run_error_analyst_minibatch("skill", items, str(pred), edit_budget=2)

    prompt = captured[0]
    assert _header(prompt, "Failed Trajectories") == ["## Failed Trajectories (1 total)"]
    assert prompt.count("### Trajectory ") == 1


def test_success_header_counts_only_shown_trajectories(captured, tmp_path):
    pred = tmp_path / "predictions"
    _write_conversation(pred, "q1", [{"type": "message", "content": "answer 42"}])
    (pred / "q2").mkdir()
    items = [
        {"id": "q1", "task_description": "What is revenue?", "hard": 1.0},
        {"id": "q2", "task_description": "What is debt?", "hard": 1.0},
    ]

    rf.run_success_analyst_minibatch("skill", items, str(pred), edit_budget=2)

    prompt = captured[0]
    assert _header(prompt, "Successful Trajectories") == ["## Successful Trajectories (1 total)"]
    assert prompt.count("### Trajectory ") == 1


def test_empty_conversation_is_not_counted(captured, tmp_path):
    pred = tmp_path / "predictions"
    _write_conversation(pred, "q1", [{"type": "message", "content": "wrong answer 7"}])
    _write_conversation(pred, "q2", [])  # an empty conversation is skipped too
    items = [
        {"id": "q1", "task_description": "What is revenue?", "hard": 0.0},
        {"id": "q2", "task_description": "What is debt?", "hard": 0.0},
    ]

    rf.run_error_analyst_minibatch("skill", items, str(pred), edit_budget=2)

    assert _header(captured[0], "Failed Trajectories") == ["## Failed Trajectories (1 total)"]


def test_header_is_unchanged_when_every_trajectory_is_shown(captured, tmp_path):
    pred = tmp_path / "predictions"
    _write_conversation(pred, "q1", [{"type": "message", "content": "wrong answer 7"}])
    _write_conversation(pred, "q2", [{"type": "message", "content": "wrong answer 8"}])
    items = [
        {"id": "q1", "task_description": "What is revenue?", "hard": 0.0},
        {"id": "q2", "task_description": "What is debt?", "hard": 0.0},
    ]

    rf.run_error_analyst_minibatch("skill", items, str(pred), edit_budget=2)

    assert _header(captured[0], "Failed Trajectories") == ["## Failed Trajectories (2 total)"]
