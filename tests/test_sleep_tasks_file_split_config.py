"""A tasks file without splits must be split the way the config says.

``run --tasks-file`` assigns splits to a reviewed task file that carries none.
It passed only the legacy ``holdout_fraction`` default to the loader, so a
configured ``val_fraction`` / ``test_fraction`` was ignored: no test slice was
held out and the gate's validation slice had the default size.
"""
from __future__ import annotations

import json

from skillopt_sleep import config
from skillopt_sleep.__main__ import main
from skillopt_sleep.mine import assign_splits
from skillopt_sleep.types import TaskRecord


def _tasks(project: str) -> list[TaskRecord]:
    return [
        TaskRecord(
            id=f"task-{index:02d}",
            project=project,
            intent=f"Review fixture {index} and report the missing example.",
            reference_kind="exact",
            reference=str(index),
        )
        for index in range(24)
    ]


def _nightly_splits(tmp_path, monkeypatch, capsys, user_config):
    project = tmp_path / "project"
    project.mkdir()
    claude_home = tmp_path / ".claude"
    claude_home.mkdir()
    monkeypatch.setattr(config, "HOME_STATE_DIR", str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps(user_config), encoding="utf-8")
    tasks_file = tmp_path / "tasks.json"
    rows = [task.to_dict() for task in _tasks(str(project))]
    for row in rows:
        del row["split"]  # an unsplit, hand-written task file
    tasks_file.write_text(
        json.dumps({"reviewed": True, "tasks": rows}), encoding="utf-8"
    )

    assert main([
        "dry-run", "--backend", "mock", "--tasks-file", str(tasks_file),
        "--project", str(project), "--claude-home", str(claude_home), "--json",
    ]) == 0
    capsys.readouterr()
    (evidence,) = tmp_path.rglob("dryrun-*.jsonl")
    events = [
        json.loads(line)
        for line in evidence.read_text(encoding="utf-8").splitlines()
    ]
    nightly = {
        event["task_id"]: event["split"]
        for event in events
        if event["event"] == "task_ready"
    }
    return nightly, _tasks(str(project))


def test_tasks_file_run_follows_configured_split_fractions(tmp_path, monkeypatch, capsys):
    nightly, tasks = _nightly_splits(
        tmp_path, monkeypatch, capsys, {"val_fraction": 0.15, "test_fraction": 0.70}
    )

    expected = {
        task.id: task.split
        for task in assign_splits(tasks, val_fraction=0.15, test_fraction=0.70, seed=42)
    }
    assert "test" in expected.values()
    assert nightly == expected


def test_tasks_file_run_without_split_config_is_unchanged(tmp_path, monkeypatch, capsys):
    nightly, tasks = _nightly_splits(tmp_path, monkeypatch, capsys, {})

    expected = {
        task.id: task.split
        for task in assign_splits(tasks, holdout_fraction=0.34, seed=42)
    }
    assert "test" not in expected.values()
    assert nightly == expected


def test_tasks_file_run_still_honors_the_legacy_holdout_fraction(tmp_path, monkeypatch, capsys):
    nightly, tasks = _nightly_splits(
        tmp_path, monkeypatch, capsys, {"holdout_fraction": 0.5}
    )

    expected = {
        task.id: task.split
        for task in assign_splits(tasks, holdout_fraction=0.5, seed=42)
    }
    assert list(nightly.values()).count("val") == list(expected.values()).count("val")
    assert nightly == expected
