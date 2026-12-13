"""SearchQA rollout rows record a single string gold answer as a one-item list."""

from __future__ import annotations

from skillopt.envs.searchqa import rollout

ITEM = {
    "id": "q1",
    "question": "What is the capital of France?",
    "context": "Paris is the capital.",
    "answers": "Paris",
}


def test_process_one_records_string_gold_answer_as_a_list(tmp_path, monkeypatch):
    monkeypatch.setattr(rollout, "is_target_exec_backend", lambda: False)
    monkeypatch.setattr(rollout, "chat_target", lambda **kwargs: ("<answer>Paris</answer>", {}))

    row = rollout.process_one(dict(ITEM), str(tmp_path), "")

    assert row["gold_answers"] == ["Paris"]
    assert row["hard"] == 1


def test_error_row_records_string_gold_answer_as_a_list(tmp_path, monkeypatch):
    good = {"id": "ok", "agent_ok": True, "hard": 1, "soft": 1.0}

    def fake_process_one(item, *args, **kwargs):
        if item["id"] == "q1":
            raise ValueError("boom")
        return dict(good)

    monkeypatch.setattr(rollout, "process_one", fake_process_one)

    rows = rollout.run_batch(
        [dict(ITEM), {"id": "ok", "question": "q", "answers": ["x"]}], str(tmp_path), "", workers=1
    )

    (error_row,) = [row for row in rows if row["id"] == "q1"]
    assert error_row["phase"] == "error"
    assert error_row["gold_answer"] == ["Paris"]


def test_process_one_scores_a_numeric_gold_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(rollout, "is_target_exec_backend", lambda: False)
    monkeypatch.setattr(rollout, "chat_target", lambda **kwargs: ("<answer>1776</answer>", {}))
    item = {"id": "q2", "question": "When was it signed?", "context": "It was signed in 1776.", "answers": [1776]}

    row = rollout.process_one(item, str(tmp_path), "")

    assert row["gold_answers"] == ["1776"]
    assert row["hard"] == 1


def test_exec_target_prompt_inlines_task_without_tool_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(rollout, "is_target_exec_backend", lambda: True)
    monkeypatch.setattr(rollout, "prepare_workspace", lambda **_kwargs: None)
    prompts = []

    def fake_run_target_exec(**kwargs):
        prompts.append(kwargs["prompt"])
        return "<answer>Paris</answer>", "trace"

    monkeypatch.setattr(rollout, "run_target_exec", fake_run_target_exec)

    row = rollout.process_one(dict(ITEM), str(tmp_path), "# Use context")

    assert row["hard"] == 1
    assert "Paris is the capital." in prompts[0]
    assert "What is the capital of France?" in prompts[0]
    assert "without using tools" in prompts[0]
