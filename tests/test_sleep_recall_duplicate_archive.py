"""Associative recall must not spend its K slots on copies of one task.

A task id hashes the project with the intent, so a request the user repeats on
several nights is mined under the same id each night, and ``add_to_archive``
appends it each time. ``recall_similar`` scored every archive row on its own,
so one recurring task filled all ``recall_k`` slots and pushed the other
similar tasks out of the dream.
"""
from __future__ import annotations

import os

from skillopt_sleep.config import load_config
from skillopt_sleep.cycle import run_sleep_cycle
from skillopt_sleep.dream import recall_similar
from skillopt_sleep.state import SleepState
from skillopt_sleep.types import TaskRecord


def _task(task_id: str, intent: str, split: str = "train") -> TaskRecord:
    return TaskRecord(
        id=task_id,
        project="/p",
        intent=intent,
        reference_kind="exact",
        reference="42",
        split=split,
        origin="real",
    )


def test_recall_returns_k_distinct_tasks_when_the_archive_repeats_one(tmp_path) -> None:
    state = SleepState(str(tmp_path / "state.json"))
    recurring = _task("a1", "summarise the weekly revenue report for finance")
    other = _task("a2", "summarise the weekly revenue numbers")
    # Night 1 mined both; nights 2 and 3 mined the recurring request again.
    state.add_to_archive([recurring.to_dict(), other.to_dict()])
    state.add_to_archive([recurring.to_dict()])
    state.add_to_archive([recurring.to_dict()])
    history = [TaskRecord.from_dict(d) for d in state.task_archive()]

    tonight = [_task("n1", "summarise the weekly revenue report")]
    recalled = recall_similar(tonight, history, 2)

    assert [t.derived_from for t in recalled] == ["a1", "a2"]
    assert len({t.id for t in recalled}) == len(recalled)


def test_cycle_archive_of_a_recurring_task_does_not_crowd_out_recall(tmp_path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "proj"
    os.makedirs(home / ".claude")
    os.makedirs(project)

    def _cfg(**extra):
        return load_config(
            claude_home=str(home / ".claude"),
            projects="invoked",
            invoked_project=str(project),
            backend="mock",
            evidence_log=False,
            **extra,
        )

    def _night_tasks():
        return [
            _task("a1", "summarise the weekly revenue report for finance"),
            _task("a2", "summarise the weekly revenue numbers"),
            _task("v1", "list the open invoices", split="val"),
        ]

    # The same two requests are mined on three nights.
    for _ in range(3):
        run_sleep_cycle(_cfg(), seed_tasks=_night_tasks(), dry_run=False)

    state = SleepState.load(_cfg().state_path)
    history = [TaskRecord.from_dict(d) for d in state.task_archive()]
    tonight = [_task("n1", "summarise the weekly revenue report")]
    recalled = recall_similar(tonight, history, 2)

    assert sorted(t.derived_from for t in recalled) == ["a1", "a2"]
