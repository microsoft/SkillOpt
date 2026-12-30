"""Check that all CLI harvest paths agree on the configured split."""

from __future__ import annotations

import json

import pytest

from skillopt_sleep import config
from skillopt_sleep.__main__ import main


@pytest.mark.parametrize("handoff", [False, True], ids=["harvest", "handoff"])
def test_exported_tasks_follow_nightly_split_configuration(tmp_path, monkeypatch, capsys, handoff):
    project = tmp_path / "project"
    project.mkdir()
    claude_home = tmp_path / ".claude"
    sessions = claude_home / "projects" / "fixture"
    sessions.mkdir(parents=True)
    monkeypatch.setattr(config, "HOME_STATE_DIR", str(tmp_path))
    (tmp_path / "config.json").write_text(
        json.dumps({
            "val_fraction": 0.15, "test_fraction": 0.70,
            "lookback_hours": 0, "llm_mine": False,
        }),
        encoding="utf-8",
    )
    for index in range(24):
        session_id = f"fixture-{index}"
        messages = [
            ("user", f"Review fixture {index} and report the missing example."),
            ("assistant", f"The example is missing in fixture {index}."),
        ]
        rows = [
            {
                "type": role, "timestamp": f"2026-12-04T0{turn}:00:00Z",
                "cwd": str(project), "sessionId": session_id,
                "message": {"role": role, "content": content},
            }
            for turn, (role, content) in enumerate(messages, 1)
        ]
        (sessions / f"{session_id}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
        )

    common = [
        "--source", "claude", "--project", str(project),
        "--claude-home", str(claude_home), "--json",
    ]
    assert main(["dry-run", "--backend", "mock", *common]) == 0
    capsys.readouterr()
    (evidence,) = tmp_path.rglob("dryrun-*.jsonl")
    events = [json.loads(line) for line in evidence.read_text(encoding="utf-8").splitlines()]
    nightly_splits = {
        event["task_id"]: event["split"] for event in events if event["event"] == "task_ready"
    }
    assert len(nightly_splits) == 24
    assert "test" in nightly_splits.values()

    if handoff:
        assert main(["dry-run", "--backend", "handoff", *common]) == 3
        snapshot = project / ".skillopt-sleep-handoff" / "tasks.json"
        exported = json.loads(snapshot.read_text(encoding="utf-8"))
    else:
        assert main(["harvest", "--backend", "mock", *common]) == 0
        exported = json.loads(capsys.readouterr().out)
    assert {task["id"]: task["split"] for task in exported["tasks"]} == nightly_splits
