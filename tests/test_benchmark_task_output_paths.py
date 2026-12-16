from __future__ import annotations

import json
import os

import pytest

from skillopt.envs.task_output import (
    _comparison_path,
    confined_task_output_dir,
    task_output_segment,
)
from skillopt.gradient.reflect import fmt_minibatch_trajectories
from skillopt.optimizer.slow_update import _read_trajectory


@pytest.mark.parametrize(
    "module_name",
    [
        "skillopt.envs.docvqa.rollout",
        "skillopt.envs.searchqa.rollout",
        "skillopt.envs.officeqa.rollout",
    ],
)
def test_rollouts_reject_unconfined_task_ids_before_running(monkeypatch, tmp_path, module_name):
    module = __import__(module_name, fromlist=["process_one"])
    reached = []

    def _bomb(*args, **kwargs):
        reached.append((args, kwargs))
        raise AssertionError("model reached for an unsafe task id")

    for name in (
        "chat_target",
        "chat_target_messages",
        "_run_offline_no_tools_process",
    ):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, _bomb)

    with pytest.raises(ValueError, match="unsafe task id"):
        module.process_one({"id": "../../escape"}, str(tmp_path / "out"), "")

    assert reached == []
    assert not (tmp_path / "escape").exists()
    assert not (tmp_path / "out").exists()


def test_live_math_id_uses_portable_directory_and_slow_update_reads_it(tmp_path):
    task_id = "202602:12"
    segment = task_output_segment(task_id, map_unsafe=True)
    assert segment.startswith("_mapped-")
    assert ":" not in segment

    pred_dir = confined_task_output_dir(
        str(tmp_path),
        task_id,
        map_unsafe=True,
    )
    os.makedirs(pred_dir)
    with open(os.path.join(pred_dir, "conversation.json"), "w", encoding="utf-8") as f:
        json.dump([{"type": "message", "content": "mapped trajectory"}], f)

    assert "mapped trajectory" in _read_trajectory(str(tmp_path), task_id)


def test_live_math_rollout_writes_and_reads_mapped_task_directory(monkeypatch, tmp_path):
    from skillopt.envs.livemathematicianbench import rollout

    monkeypatch.setattr(rollout, "is_target_exec_backend", lambda: False)
    monkeypatch.setattr(
        rollout,
        "chat_target",
        lambda **_kwargs: ("<answer>A</answer>", None),
    )
    task_id = "202602:12"
    item = {
        "id": task_id,
        "question": "Pick A.",
        "choices": [
            {"label": "A", "text": "A"},
            {"label": "B", "text": "B"},
        ],
        "correct_choice": {"label": "A", "text": "A"},
    }

    result = rollout.process_one(item, str(tmp_path), "")

    segment = task_output_segment(task_id, map_unsafe=True)
    assert result["hard"] == 1
    assert (tmp_path / "predictions" / segment / "conversation.json").is_file()
    assert not (tmp_path / "predictions" / task_id).exists()
    assert "<answer>A</answer>" in _read_trajectory(str(tmp_path), task_id)


def test_slow_update_reads_legacy_confined_live_math_directory(tmp_path):
    task_id = "202602:12"
    legacy_dir = tmp_path / "predictions" / task_id
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "conversation.json").write_text(
        json.dumps([{"type": "message", "content": "legacy trajectory"}]),
        encoding="utf-8",
    )

    assert "legacy trajectory" in _read_trajectory(str(tmp_path), task_id)


def test_slow_update_never_reads_escaping_legacy_directory(tmp_path):
    outside = tmp_path.parent / "escape" / "conversation.json"
    outside.parent.mkdir(exist_ok=True)
    outside.write_text(
        json.dumps([{"type": "message", "content": "outside trajectory"}]),
        encoding="utf-8",
    )

    assert _read_trajectory(str(tmp_path), "../../escape") == "(trajectory not available)"


def test_confined_task_output_dir_rejects_symlink_escape(tmp_path):
    predictions = tmp_path / "out" / "predictions"
    predictions.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        os.symlink(outside, predictions / "task-1", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are not available on this host")

    with pytest.raises(ValueError, match="escapes predictions"):
        confined_task_output_dir(str(tmp_path / "out"), "task-1")


@pytest.mark.skipif(os.name != "nt", reason="Windows extended path semantics")
def test_comparison_path_removes_windows_extended_prefix():
    assert _comparison_path(r"\\?\C:\work") == _comparison_path(r"C:\work")
    assert _comparison_path(r"\\?\UNC\server\share") == r"\\server\share"


def _write_rollout_outputs(task_dir, *, conversation=None, system_prompt=None, preview=None):
    task_dir.mkdir(parents=True, exist_ok=True)
    if conversation is not None:
        (task_dir / "conversation.json").write_text(
            json.dumps([{"type": "message", "role": "user", "content": conversation}]),
            encoding="utf-8",
        )
    if system_prompt is not None:
        (task_dir / "target_system_prompt.txt").write_text(system_prompt, encoding="utf-8")
    if preview is not None:
        (task_dir / "spreadsheet_preview.txt").write_text(preview, encoding="utf-8")


def test_reflect_reads_mapped_live_math_task_directory(tmp_path):
    task_id = "202602:12"
    segment = task_output_segment(task_id, map_unsafe=True)
    _write_rollout_outputs(
        tmp_path / "predictions" / segment,
        conversation="mapped trajectory",
        system_prompt="mapped system prompt",
        preview="mapped spreadsheet preview",
    )

    formatted = fmt_minibatch_trajectories(
        [{"id": task_id, "task_description": "Pick A.", "n_turns": 1}],
        str(tmp_path / "predictions"),
    )

    assert "mapped trajectory" in formatted
    assert "mapped system prompt" in formatted
    assert "mapped spreadsheet preview" in formatted


def test_reflect_reads_legacy_live_math_task_directory(tmp_path):
    task_id = "202602:12"
    _write_rollout_outputs(tmp_path / "predictions" / task_id, conversation="legacy trajectory")

    formatted = fmt_minibatch_trajectories(
        [{"id": task_id, "task_description": "Pick A.", "n_turns": 1}],
        str(tmp_path / "predictions"),
    )

    assert "legacy trajectory" in formatted


def test_reflect_never_reads_escaping_legacy_directory(tmp_path):
    (tmp_path / "predictions").mkdir()
    outside = tmp_path.parent / "reflect-escape" / "conversation.json"
    outside.parent.mkdir(exist_ok=True)
    outside.write_text(
        json.dumps([{"type": "message", "content": "outside trajectory"}]),
        encoding="utf-8",
    )

    formatted = fmt_minibatch_trajectories(
        [{"id": "../../reflect-escape", "task_description": "escape attempt", "n_turns": 1}],
        str(tmp_path / "predictions"),
    )

    assert formatted == ""


@pytest.mark.parametrize(
    "task_id",
    ["202602:12\x00", "\ud800"],
    ids=["nul-byte", "lone-surrogate"],
)
def test_reflect_skips_unreadable_task_id_without_aborting(tmp_path, task_id):
    _write_rollout_outputs(tmp_path / "predictions" / "task-1", conversation="ordinary trajectory")

    formatted = fmt_minibatch_trajectories(
        [
            {"id": task_id, "task_description": "unreadable id", "n_turns": 1},
            {"id": "task-1", "task_description": "ordinary id", "n_turns": 1},
        ],
        str(tmp_path / "predictions"),
    )

    assert "unreadable id" not in formatted
    assert "ordinary trajectory" in formatted


def test_reflect_refuses_legacy_directory_symlinked_outside_predictions(tmp_path):
    task_id = "202602:12"
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    outside = tmp_path / "outside"
    _write_rollout_outputs(outside, conversation="outside trajectory")
    try:
        os.symlink(outside, predictions / task_id, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are not available on this host")

    formatted = fmt_minibatch_trajectories(
        [{"id": task_id, "task_description": "symlink escape", "n_turns": 1}],
        str(predictions),
    )

    assert formatted == ""


def test_reflect_refuses_legacy_directory_it_cannot_compare(monkeypatch, tmp_path):
    # os.path.commonpath raises for paths on different drives on Windows.
    task_id = "202602:12"
    _write_rollout_outputs(tmp_path / "predictions" / task_id, conversation="legacy trajectory")

    def _different_drives(paths):
        raise ValueError("Paths don't have the same drive")

    with monkeypatch.context() as patched:
        patched.setattr(os.path, "commonpath", _different_drives)
        formatted = fmt_minibatch_trajectories(
            [{"id": task_id, "task_description": "other drive", "n_turns": 1}],
            str(tmp_path / "predictions"),
        )

    assert formatted == ""


def test_reflect_legacy_fallback_stays_inside_the_given_prediction_dir(tmp_path):
    task_id = "202602:12"
    _write_rollout_outputs(tmp_path / "predictions" / task_id, conversation="sibling trajectory")
    (tmp_path / "preds").mkdir()

    formatted = fmt_minibatch_trajectories(
        [{"id": task_id, "task_description": "sibling", "n_turns": 1}],
        str(tmp_path / "preds"),
    )

    assert formatted == ""
