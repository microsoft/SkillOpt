"""A shared results file may include tasks outside the requested split."""

import json

import pytest

from skillopt.envs.docvqa import rollout as docvqa
from skillopt.envs.livemathematicianbench import rollout as livemath
from skillopt.envs.officeqa import rollout as officeqa
from skillopt.envs.searchqa import rollout as searchqa
from skillopt.utils import compute_score


@pytest.mark.parametrize("runner", [docvqa, livemath, officeqa, searchqa])
def test_resume_scores_only_requested_ids(tmp_path, runner):
    saved = [
        {"id": "train", "hard": 1, "soft": 1.0},
        {"id": "42", "hard": 0, "soft": 0.5},
    ]
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in saved), encoding="utf-8")

    results = runner.run_batch([{"id": 42}], str(tmp_path), "")
    assert compute_score(results) == (0.0, 0.5)
    assert results == [saved[1]]
    assert runner.run_batch([], str(tmp_path), "") == []
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == saved


def test_searchqa_resume_runs_pending_test_item_once(tmp_path, monkeypatch):
    calls = []

    def answer(**kwargs):
        calls.append(kwargs["user"])
        return "<answer>Paris</answer>", {}

    monkeypatch.setattr(searchqa, "is_target_exec_backend", lambda: False)
    monkeypatch.setattr(searchqa, "chat_target", answer)
    train = {"id": "train", "question": "Capital of France?", "answers": ["Paris"]}
    test = {"id": "test", "question": "Capital of Italy?", "answers": ["Rome"]}

    assert compute_score(searchqa.run_batch([train], str(tmp_path), "")) == (1.0, 1.0)
    for _ in range(2):
        rows = searchqa.run_batch([test], str(tmp_path), "")
        assert compute_score(rows) == (0.0, 0.0)
        assert [row["id"] for row in rows] == ["test"]
    assert len(calls) == 2
