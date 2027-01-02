# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: MIT
"""Offline stand-in for the Dokimi tasks run process."""
import argparse
import json
from pathlib import Path


def make_artifact(trials_dir, harness, task_ids, reps, model):
    """A fake runner's complete, deterministic task_runs.v1; each repeat has a distinct verdict."""
    records = []
    tasks = []
    for task in task_ids:
        tasks.append({"name": task, "path": str(trials_dir / task),
                      "metadata": {}, "agent": {}, "environment": {}, "verifier": {}})
        for repeat in range(1, reps + 1):
            harness_dir = harness.replace("/", "_").replace(":", "_").replace(" ", "_")
            path = trials_dir / task / harness_dir / f"run{repeat}"
            path.mkdir(parents=True)
            reward = (repeat - 1) % 2
            records.append({
                "task": task, "harness": harness, "repeat": repeat, "model": model, "output_dir": str(path),
                "reward": reward, "passed": bool(reward), "returncode": 0, "elapsed_sec": 1.25,
                "metrics": {"operation_count": 1, "operations_by_type": {"harness": 1}, "dry_run": False},
                "operations": [{"name": harness, "type": "harness", "status": "ok", "elapsed_sec": 0, "metadata": {}}],
            })
    n = len(records)
    passed = sum(r["passed"] for r in records)
    stats = {"n": n, "passed": passed, "elapsed_sec": n * 1.25, "operation_count": n,
             "operations_by_type": {"harness": n}, "pass_rate": passed / n, "avg_reward": passed / n}
    return {"schema_version": "task_runs.v1", "harnesses": [harness], "model": model, "tasks": tasks,
            "repeats": reps, "results": records, "summary": {"per_harness": {harness: stats}, "comparisons": {}}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["tasks"])
    parser.add_argument("subcommand", choices=["run"])
    for option in ("tasks-root", "tasks", "harness", "model", "out-dir", "out", "out-md"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--reps", required=True, type=int)
    args = parser.parse_args()
    artifact = make_artifact(Path(args.out_dir), args.harness, args.tasks.split(","), args.reps, args.model)
    for record in artifact["results"]:
        event = {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Read", "input": {"path": "private-solver-input"}},
        ]}}
        (Path(record["output_dir"]) / "solver.jsonl").write_text(json.dumps(event))
    Path(args.out).write_text(json.dumps(artifact))
