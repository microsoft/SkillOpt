# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: MIT
"""Validate a Dokimi task sweep and project train evidence into SkillOpt's reflection format."""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

from skillopt.envs.task_output import task_output_segment

PINNED_COMMIT = "3a040c9f14ed0acb5b764e49264f533696316f75"
_TOOLS = {"Bash", "Edit", "Read", "Write", "Glob", "Grep", "Skill"}
_FAILURE_FLAGS = (
    "dry_run", "error", "solver_error", "timed_out",
    "verifier_timeout", "missing_step_verdict", "recompile_failed",
)


def cell_repeat(record: dict) -> int:
    """Dokimi omits repeat for single-shot runs on the pinned CLI."""
    name = Path(record.get("output_dir") or "").name
    match = re.fullmatch(r"run([1-9][0-9]*)", name)
    if "repeat" in record:
        repeat = record["repeat"]
    elif match:
        repeat = int(match[1])
    else:
        raise ValueError(f"Missing Dokimi repeat and legacy runN directory for {record.get('task')}")
    if type(repeat) is not int or repeat < 1 or (match and repeat != int(match[1])):
        raise ValueError(f"Inconsistent Dokimi repeat and output_dir for {record.get('task')}")
    return repeat


def require_schema_validator():
    """Defer the optional dependency until setup, before spending a rollout."""
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise RuntimeError("Install skillopt[dokimi] to validate task_runs.v1") from exc
    return Draft202012Validator


def validate_schema(artifact: dict, schema_path: Path) -> None:
    # Use the schema shipped alongside the CLI that produced the primary JSON.
    validator_cls = require_schema_validator()
    validator = validator_cls(json.loads(schema_path.read_text(encoding="utf-8")))
    error = next(validator.iter_errors(artifact), None)
    if error is not None:
        # Schema errors can contain the raw instance (including commands and log tails).
        raise ValueError(f"Invalid task_runs.v1 at {error.json_path} ({error.validator})")


def validate_cells(
    artifact: dict, *, harness: str, task_ids: list[str],
    reps: int, trials_dir: Path, model: str,
) -> dict[tuple[str, int], dict]:
    if (artifact.get("schema_version") != "task_runs.v1" or artifact.get("repeats") != reps
            or artifact.get("model") != model or artifact.get("harnesses") != [harness]
            or sorted(task["name"] for task in artifact["tasks"]) != sorted(task_ids)):
        raise ValueError("Dokimi task_runs.v1 header differs from requested sweep")
    expected = {(task, repeat) for task in task_ids for repeat in range(1, reps + 1)}
    cells = {}
    directories = set()
    root = trials_dir.resolve()
    for record in artifact["results"]:
        task = record["task"]
        if record["harness"] != harness or task not in task_ids or record.get("model") != model:
            raise ValueError(f"Unexpected task, harness or model in Dokimi row for {task}")
        output = record.get("output_dir")
        if not output:
            raise ValueError(f"Missing Dokimi output_dir for {task}")
        path = Path(output).resolve()
        # Each invocation runs one harness. Only accept this invocation's cell tree,
        # including for legacy rows where the directory is the sole repeat indicator.
        if not path.is_relative_to(root) or len(parts := path.relative_to(root).parts) != 3 or parts[0] != task:
            raise ValueError(f"Unexpected Dokimi cell directory for {task}")
        repeat = cell_repeat(record)
        key = (task, repeat)
        if key not in expected or key in cells or path in directories:
            raise ValueError(f"Unexpected or duplicate Dokimi cell {key}")
        directories.add(path)
        _validate_verdict(record, key)
        cells[key] = record
    if missing := expected - cells.keys():
        raise ValueError(f"Missing Dokimi cells {sorted(missing)}")
    if cells and not any(r["passed"] for r in cells.values()) and not any(
        _agent_evidence(Path(r["output_dir"]) / "solver.jsonl")[0] for r in cells.values()
    ):
        raise ValueError("All Dokimi cells failed with no agent output")
    return cells


def _validate_verdict(record: dict, key: tuple[str, int]) -> None:
    metrics = record["metrics"]
    for flag in _FAILURE_FLAGS:
        if metrics.get(flag):
            raise ValueError(f"Dokimi cell {key}: {flag}")
    reason = metrics.get("terminal_reason")
    if reason is not None and reason not in ("completed", "success"):
        raise ValueError(f"Dokimi cell {key}: solver did not complete ({reason})")
    # The pinned Docker harness also uses 124 for verifier timeouts.
    marker = metrics.get("solver_timeout")
    timeout = marker is not None and marker is not False
    if timeout:
        known = isinstance(marker, str) and re.fullmatch(
            r"killed after [0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?s, no result event", marker,
        )
        if not known or reason is not None or metrics.get("solver_started") is False:
            raise ValueError(f"Dokimi cell {key}: ambiguous solver timeout")
    if record.get("returncode") != (124 if timeout else 0) or (timeout and record["passed"]):
        raise ValueError(f"Dokimi cell {key}: harness exit {record.get('returncode')}")
    operations = record["operations"]
    if not operations or any(op["status"] != "ok" for op in operations):
        raise ValueError(f"Dokimi cell {key}: incomplete harness operations")
    reward = record.get("reward")
    if type(reward) not in (int, float) or reward not in (0, 1) or record["passed"] is not bool(reward):
        raise ValueError(f"Dokimi cell {key}: missing or inconsistent binary verifier reward")


def _agent_evidence(trace: Path) -> tuple[bool, list[str]]:
    if trace.is_symlink():
        raise ValueError("Unexpected solver trace link")
    if not trace.is_file():
        return False, []
    tools = []
    output = False
    with trace.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                if line.endswith(b"\n"):
                    raise
                break  # Interrupted write at the end of a solver stream.
            if event.get("type") != "assistant":
                continue
            blocks = event.get("message", {}).get("content")
            if not isinstance(blocks, list):
                continue
            for block in blocks:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text" and block.get("text"):
                    output = True
                if block.get("type") == "tool_use" and block.get("name"):
                    output = True
                    if block["name"] in _TOOLS:
                        tools.append(block["name"])
                        if len(tools) == 40:
                            return True, tools
    return output, tools


def _objective_metrics(record: dict, dokimi_commit: str | None) -> dict:
    metrics = record["metrics"]
    coverage = metrics.get("cost_coverage")
    if isinstance(coverage, dict):
        full_price = coverage.get("status") == "complete"
    else:
        # On the pinned Claude solver, cost_known_calls counts terminal session
        # receipts and n_calls counts turns. One receipt covers the whole session.
        full_price = (
            "cost_coverage" not in metrics
            and dokimi_commit == PINNED_COMMIT
            and metrics.get("mode") == "claude"
            and metrics.get("cost_known_calls") == 1
        )
    return {
        "cost_usd": metrics.get("cost_usd") if full_price else None,
        "elapsed_sec": record.get("elapsed_sec"),
        "n_skill_invocations": metrics.get("n_skill_invocations"),
        "total_tokens": metrics.get("total_tokens"),
    }


def result_rows(
    cells: dict[tuple[str, int], dict], *, items: list[dict], reps: int,
    tasks_root: Path, out_dir: Path, dokimi_commit: str | None = None,
) -> list[dict]:
    rows = []
    for item in items:
        task = item["id"]
        for repeat in range(1, reps + 1):
            record = cells[task, repeat]
            reward = record["reward"]
            row_id = task if reps == 1 else f"{task}#run{repeat}"
            row = {"id": row_id, "task_id": task, "repeat": repeat, "task_type": item["task_type"],
                   "hard": int(reward), "soft": float(reward),
                   "metrics": _objective_metrics(record, dokimi_commit)}
            if record["metrics"].get("solver_timeout"):
                row["fail_reason"] = "solver_timeout"
            if item["phase"] == "train":
                if item["split"] != "train":
                    raise ValueError("Reflection requires a training split")
                directory = (tasks_root / task).resolve()
                instruction_path = directory / "instruction.md"
                trial = Path(record["output_dir"])
                trace = trial / "solver.jsonl"
                if (directory.parent != tasks_root.resolve() or instruction_path.is_symlink()
                        or trace.is_symlink()):
                    raise ValueError(f"Unexpected train evidence path for {task}")
                instruction = instruction_path.read_text(encoding="utf-8")
                if not trace.exists() and "fail_reason" not in row:
                    raise ValueError(f"Missing solver trace for {task}")
                _, tools = _agent_evidence(trace)
                verdict = "passed" if reward else "failed"
                outcome = "Solver timed out" if "fail_reason" in row else f"Verifier {verdict}"
                conversation = [
                    {"role": "user", "content": instruction},
                    {"role": "assistant", "content": f"Tools: {', '.join(tools) or '(none)'}. {outcome}."},
                ]
                segment = task_output_segment(row_id, map_unsafe=True)
                destination = out_dir / "predictions" / segment
                _write_conversation(destination, conversation)
            rows.append(row)
    return rows


def _write_conversation(directory: Path, messages: list[dict]) -> None:
    # The standard reflector also reads optional sidecars. A retry may replace
    # our own projection, but must never pick up files from another adapter.
    if directory.is_symlink() or directory.parent.is_symlink():
        raise ValueError(f"Unexpected link in Dokimi reflection directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    if any(p.name != "conversation.json" or not p.is_file() or p.is_symlink() for p in directory.iterdir()):
        raise ValueError(f"Unexpected files in Dokimi reflection directory: {directory}")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory.parent, delete=False) as stream:
        json.dump(messages, stream, indent=2)
    temporary = Path(stream.name)
    try:
        temporary.replace(directory / "conversation.json")
    finally:
        temporary.unlink(missing_ok=True)
