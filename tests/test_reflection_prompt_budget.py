import json

from skillopt.gradient.reflect import fmt_minibatch_trajectories


def _write_task(prediction_dir, task_id, *, system_prompt, conversation):
    task_dir = prediction_dir / task_id
    task_dir.mkdir(parents=True)
    (task_dir / "conversation.json").write_text(
        json.dumps(conversation),
        encoding="utf-8",
    )
    (task_dir / "target_system_prompt.txt").write_text(
        system_prompt,
        encoding="utf-8",
    )


def test_minibatch_deduplicates_identical_target_system_prompts(tmp_path):
    predictions = tmp_path / "predictions"
    shared_prompt = "SHARED TARGET SYSTEM PROMPT " * 20
    for task_id, answer in (("one", "first"), ("two", "second")):
        _write_task(
            predictions,
            task_id,
            system_prompt=shared_prompt,
            conversation=[{"role": "assistant", "content": answer}],
        )

    formatted = fmt_minibatch_trajectories(
        [
            {"id": "one", "task_description": "A"},
            {"id": "two", "task_description": "B"},
        ],
        str(predictions),
    )

    assert formatted.count(shared_prompt.strip()) == 1
    assert "Identical to Trajectory 1; omitted" in formatted
    assert "first" in formatted
    assert "second" in formatted


def test_minibatch_applies_per_trajectory_middle_clip(tmp_path):
    predictions = tmp_path / "predictions"
    _write_task(
        predictions,
        "one",
        system_prompt="system",
        conversation=[
            {
                "role": "assistant",
                "content": "START-" + ("x" * 5000) + "-END",
            }
        ],
    )

    formatted = fmt_minibatch_trajectories(
        [{"id": "one", "task_description": "A"}],
        str(predictions),
        max_chars_per_trajectory=1200,
    )

    assert "START-" in formatted
    assert "-END" in formatted
    assert "middle omitted" in formatted
    assert len(formatted) < 1500
