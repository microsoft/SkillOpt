"""Regression tests for consolidate._split hold-out contract.

test-split tasks must never enter train or val. An all-test batch must not
silently fall back to using the held-out set for consolidation.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest

import pytest

from skillopt_sleep.__main__ import main
from skillopt_sleep.config import load_config
from skillopt_sleep.consolidate import _split
from skillopt_sleep.cycle import run_sleep_cycle
from skillopt_sleep.tasks_file import load_tasks_file, write_tasks_file
from skillopt_sleep.types import TaskRecord


def _ids(tasks):
    return sorted(t.id for t in tasks)


@pytest.mark.parametrize("entrypoint", ["tasks-file", "seeded-cycle"])
def test_dream_tasks_cannot_enter_either_measured_split(tmp_path, entrypoint):
    project = tmp_path / "project"
    project.mkdir()
    claude_home = tmp_path / ".claude"
    assignments = [
        ("real-train", "train", "real"),
        ("real-validation", "val", "real"),
        ("real-test", "test", "real"),
        ("dream-validation", "holdout", "dream"),
        ("dream-test", "test", "dream"),
    ]
    tasks = [
        TaskRecord(
            id=task_id, project=str(project), intent=f"Check {task_id}",
            split=split, origin=origin, reference_kind="exact", reference=task_id,
        )
        for task_id, split, origin in assignments
    ]
    if entrypoint == "tasks-file":
        tasks_path = write_tasks_file(
            str(tmp_path / "tasks.json"),
            {"reviewed": True, "tasks": [task.to_dict() for task in tasks]},
        )
        assert main([
            "dry-run", "--backend", "mock", "--project", str(project),
            "--claude-home", str(claude_home), "--tasks-file", tasks_path,
        ]) == 0
    else:
        cfg = load_config(
            backend="mock", invoked_project=str(project), projects="invoked",
            claude_home=str(claude_home),
        )
        run_sleep_cycle(cfg, seed_tasks=tasks, dry_run=True)

    (evidence,) = tmp_path.rglob("dryrun-*.jsonl")
    events = [json.loads(line) for line in evidence.read_text(encoding="utf-8").splitlines()]
    splits = {event["task_id"]: event["split"] for event in events if event["event"] == "task_ready"}
    assert splits == {
        "real-train": "train",
        "real-validation": "val",
        "real-test": "test",
        "dream-validation": "train",
        "dream-test": "train",
    }
    (test_score,) = (event for event in events if event["event"] == "held_out_score")
    assert test_score["n_test"] == 1


class TestConsolidateSplit(unittest.TestCase):
    def test_all_test_batch_does_not_leak_into_train_or_val(self):
        tasks = [
            TaskRecord(id="t0", project="p", intent="do X", split="test"),
            TaskRecord(id="t1", project="p", intent="do Y", split="test"),
            TaskRecord(id="t2", project="p", intent="do Z", split="test"),
        ]
        train, val, _leaked = _split(tasks)
        self.assertEqual(train, [])
        self.assertEqual(val, [])

    def test_all_test_via_tasks_file_path_does_not_leak(self):
        tasks = [
            TaskRecord(id="t0", project="p", intent="do X", split="test"),
            TaskRecord(id="t1", project="p", intent="do Y", split="test"),
            TaskRecord(id="t2", project="p", intent="do Z", split="test"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = write_tasks_file(
                os.path.join(tmp, "tasks.json"),
                {"tasks": [t.to_dict() for t in tasks]},
            )
            loaded, _ = load_tasks_file(path)
            train, val, _leaked = _split(loaded)
        self.assertEqual(_ids(train), [])
        self.assertEqual(_ids(val), [])
        self.assertEqual({t.split for t in loaded}, {"test"})

    def test_train_only_falls_back_val_to_train(self):
        tasks = [
            TaskRecord(id="a", project="p", intent="A", split="train"),
            TaskRecord(id="b", project="p", intent="B", split="train"),
        ]
        train, val, _leaked = _split(tasks)
        self.assertEqual(_ids(train), ["a", "b"])
        self.assertEqual(_ids(val), ["a", "b"])

    def test_train_plus_test_without_val_gates_on_train_not_test(self):
        tasks = [
            TaskRecord(id="tr", project="p", intent="train", split="train"),
            TaskRecord(id="te", project="p", intent="test", split="test"),
        ]
        train, val, _leaked = _split(tasks)
        self.assertEqual(_ids(train), ["tr"])
        self.assertEqual(_ids(val), ["tr"])
        self.assertNotIn("te", _ids(train) + _ids(val))

    def test_explicit_train_val_test_keeps_partitions(self):
        tasks = [
            TaskRecord(id="tr", project="p", intent="train", split="train"),
            TaskRecord(id="va", project="p", intent="val", split="val"),
            TaskRecord(id="te", project="p", intent="test", split="test"),
        ]
        train, val, _leaked = _split(tasks)
        self.assertEqual(_ids(train), ["tr"])
        self.assertEqual(_ids(val), ["va"])

    def test_legacy_holdout_name_maps_to_val(self):
        tasks = [
            TaskRecord(id="tr", project="p", intent="train", split="replay"),
            TaskRecord(id="va", project="p", intent="val", split="holdout"),
            TaskRecord(id="te", project="p", intent="test", split="test"),
        ]
        train, val, _leaked = _split(tasks)
        self.assertEqual(_ids(train), ["tr"])
        self.assertEqual(_ids(val), ["va"])


if __name__ == "__main__":
    unittest.main()
