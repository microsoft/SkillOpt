# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: MIT
import json
from pathlib import Path

import pytest

from skillopt.envs.dokimi.results import result_rows, validate_cells
from skillopt.envs.task_output import task_output_segment
from skillopt.gradient.reflect import fmt_minibatch_trajectories
from tests.fixtures.dokimi_cli import make_artifact


@pytest.fixture
def sweep(tmp_path):
    options = dict(trials_dir=tmp_path / "trials", harness="docker-claude-skill:/seed", task_ids=["task"],
                   reps=2, model="haiku")
    return make_artifact(**options), options


def test_scores_and_legacy_run_number(sweep, tmp_path):
    artifact, options = sweep
    first = artifact["results"][0]
    del first["repeat"]
    # Explicit repeat is authoritative even if the CLI changes its directory naming.
    artifact["results"][1]["output_dir"] += "-trial"
    # A timed-out *solution* is a verdict when the verifier completed.
    first.update(stdout_tail="TimeoutExpired in test_solution.py", stderr_tail="")
    cells = validate_cells(artifact, **options)
    for split in ["train", "val", "test"]:
        rows = result_rows(cells, items=[dict(id="task", task_type="coding", phase="eval", split=split)],
                           reps=2, tasks_root=tmp_path / "inaccessible", out_dir=tmp_path / split)
        assert [row["hard"] for row in rows] == [0, 1]
        assert [row["soft"] for row in rows] == [0.0, 1.0]
        assert [row["repeat"] for row in rows] == [1, 2]
        assert len({row["id"] for row in rows}) == 2
        assert {row["task_id"] for row in rows} == {"task"}
        assert not (tmp_path / split / "predictions").exists()


@pytest.mark.parametrize(("path", "value"), [
    (("schema_version",), "task_runs.v2"), (("model",), "wrong"), (("repeats",), 3),
    (("tasks",), []),
    (("results", 0, "task"), "holdout"), (("results", 0, "harness"), "docker-null"),
    (("results", 0, "model"), "wrong"), (("results", 0, "repeat"), 3),
    (("results", 0, "output_dir"), "/other/task/harness/run1"),
    (("results", 0, "operations"), []), (("results", 0, "operations", 0, "status"), "error"),
    (("results", 0, "passed"), True), (("results", 0, "returncode"), 124),
    (("results", 0, "metrics", "terminal_reason"), "api_error"),
    *[(("results", 0, "reward"), invalid) for invalid in [False, "0", 2, 0.5, None]],
    *[(("results", 0, "metrics", flag), True) for flag in [
        "dry_run", "error", "solver_error", "solver_timeout", "verifier_timeout",
        "timed_out", "missing_step_verdict", "recompile_failed",
    ]],
])
def test_invalid_field_aborts(sweep, path, value):
    artifact, options = sweep
    target = artifact
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        validate_cells(artifact, **options)


@pytest.mark.parametrize("case", ["missing", "duplicate", "foreign_repeat", "bad_legacy_repeat"])
def test_invalid_matrix_aborts(sweep, case):
    artifact, options = sweep
    row = artifact["results"][0]
    if case == "missing":
        artifact["results"].pop()
    elif case == "duplicate":
        artifact["results"].append(row)
    elif case == "foreign_repeat":
        row["repeat"] = 3
        row["output_dir"] = row["output_dir"].replace("run1", "run3")
    else:
        del row["repeat"]
        row["output_dir"] += ".backup"
    with pytest.raises(ValueError):
        validate_cells(artifact, **options)


def test_native_reflection_reads_bounded_public_evidence(sweep, tmp_path):
    artifact, options = sweep
    cells = validate_cells(artifact, **options)
    tasks = tmp_path / "tasks"
    (tasks / "task").mkdir(parents=True)
    (tasks / "task/instruction.md").write_text("Public task statement")
    other = {"type": "tool_use", "name": "private tool", "input": {"command": "private code"}}
    read = {**other, "name": "Read"}
    trace = [
        {"type": "assistant", "message": {"content": [other, {"type": "text", "text": "private answer"}] + [read] * 50}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "content": "private response"}]}},
    ]
    out = tmp_path / "reflect"
    for row in artifact["results"]:
        stream = trace if row["repeat"] == 1 else []
        (Path(row["output_dir"]) / "solver.jsonl").write_text("\n".join(map(json.dumps, stream)))
    items = [dict(id="task", task_type="coding", phase="train", split="train")]
    rows = result_rows(cells, items=items, reps=2, tasks_root=tasks, out_dir=out)
    # A retry in the same trainer step replaces the projected conversations.
    assert result_rows(cells, items=items, reps=2, tasks_root=tasks, out_dir=out) == rows
    for row in rows:
        segment = task_output_segment(row["id"], map_unsafe=True)
        assert (out / "predictions" / segment / "conversation.json").is_file()
    prompt = fmt_minibatch_trajectories(rows, str(out / "predictions"))
    assert prompt.count("Public task statement") == 2
    assert prompt.count("Read") == 40
    assert "Verifier failed" in prompt and "Tools: (none). Verifier passed" in prompt
    assert "private" not in prompt
    items[0]["split"] = "val"
    with pytest.raises(ValueError, match="training split"):
        result_rows(cells, items=items, reps=2, tasks_root=tasks, out_dir=tmp_path / "invalid")


@pytest.mark.parametrize(("coverage", "commit", "known", "price", "expected"), [
    ("complete", None, 1, 0.0, 0.0),
    ("complete", None, 1, 0.1, 0.1),
    ("complete", None, 1, None, None),
    ("partial", None, 1, 0.1, None),
    ("unknown", None, 1, 0.0, None),
    (None, "other", 1, 0.1, None),
    (None, "3a040c9f14ed0acb5b764e49264f533696316f75", 0, 0.1, None),
    (None, "3a040c9f14ed0acb5b764e49264f533696316f75", 1, 0.1, 0.1),
])
def test_named_rollout_measurements(sweep, tmp_path, coverage, commit, known, price, expected):
    artifact, options = sweep
    for record in artifact["results"]:
        record["metrics"].update(mode="claude", cost_usd=price, n_calls=4, cost_known_calls=known,
                                 n_skill_invocations=0, total_tokens=220)
        if coverage is not None:
            record["metrics"]["cost_coverage"] = {"status": coverage, "scope": "session",
                                                 "source": "claude_result.total_cost_usd"}
    cells = validate_cells(artifact, **options)
    rows = result_rows(cells, items=[dict(id="task", task_type="coding", phase="eval", split="test")],
                       reps=2, tasks_root=tmp_path, out_dir=tmp_path, dokimi_commit=commit)
    assert rows[0]["metrics"] == {"cost_usd": expected, "elapsed_sec": 1.25,
                                 "n_skill_invocations": 0, "total_tokens": 220}
    assert [r["hard"] for r in rows] == [0, 1]
    assert not (tmp_path / "predictions").exists()
