# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: MIT
"""Summarize one completed smoke phase without rerunning either model."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

part = Path(sys.argv[1])
results = part / "results"
attempts = []
for path in sorted(results.rglob("tasks.json")):
    artifact = json.loads(path.read_text())
    validated = json.loads(path.with_name("rollouts.json").read_text())
    # The smoke configs request one repetition of each task. rollouts.json
    # contains the checked repeat, including for older Dokimi writers.
    if artifact["repeats"] != 1:
        raise SystemExit("The smoke summary expects a single repetition")
    repeats = {row["task_id"]: row["repeat"] for row in validated}
    for row in artifact["results"]:
        attempts.append({
            "artifact": str(path.relative_to(part)),
            "task": row["task"],
            "repeat": repeats[row["task"]],
            "reward": row["reward"],
            "seconds": row["elapsed_sec"],
            "cost_usd": row["metrics"].get("cost_usd"),
            "n_calls": row["metrics"].get("n_calls"),
            "cost_known_calls": row["metrics"].get("cost_known_calls"),
            "tokens": row["metrics"].get("total_tokens"),
        })
if not attempts:
    raise SystemExit("No Dokimi attempts recorded")
prices = [r["cost_usd"] for r in attempts]
report = {
    "attempts": attempts,
    "dokimi_seconds": sum(r["seconds"] for r in attempts),
    "dokimi_reported_cost_usd": sum(prices) if None not in prices else None,
}
if sys.argv[2] == "train":
    history = json.loads((results / "history.json").read_text())
    summary = json.loads((results / "summary.json").read_text())
    usage = summary["token_summary"]
    if len(history) != 1 or not usage.get("analyst", {}).get("calls"):
        raise SystemExit("Expected one optimization step and a recorded reflection call")
    report.update(action=history[0]["action"], optimizer_usage=usage, optimizer_cost_usd=None)
    frozen = part.parent / "frozen"
    frozen.mkdir()
    selected = frozen / "best_skill.md"
    shutil.copyfile(results / "best_skill.md", selected)
    digest = hashlib.sha256(selected.read_bytes()).hexdigest()
    (frozen / "SHA256SUMS").write_text(f"{digest}  best_skill.md\n")
    report["selected_body_sha256"] = digest
else:
    report["holdout"] = json.loads((results / "eval_summary.json").read_text())
(part / "cost-and-results.json").write_text(json.dumps(report, indent=2) + "\n")
