"""A shared results file may include tasks outside the requested split."""

import json

import pytest

from skillopt.envs.docvqa import rollout as docvqa
from skillopt.envs.livemathematicianbench import rollout as livemath
from skillopt.envs.officeqa import rollout as officeqa
from skillopt.envs.searchqa import rollout as searchqa
from skillopt.envs.task_output import open_results_for_append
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


@pytest.mark.parametrize("runner", [docvqa, livemath, officeqa, searchqa])
@pytest.mark.parametrize(
    ("last_line", "first_calls"),
    [
        ('{"id": "saved", "hard": 1, "soft": 1.0}', ["new"]),
        ('{"id": "saved", "hard": 1, "so', ["new", "saved"]),
    ],
    ids=["complete-row", "cut-off-row"],
)
def test_resume_starts_a_new_line_after_an_unterminated_row(
    tmp_path, monkeypatch, runner, last_line, first_calls
):
    calls = []

    def process_one(item, *args, **kwargs):
        calls.append(item["id"])
        return {"id": item["id"], "hard": 0, "soft": 0.5}

    monkeypatch.setattr(runner, "process_one", process_one)
    path = tmp_path / "results.jsonl"
    path.write_text(last_line, encoding="utf-8")
    items = [{"id": "saved"}, {"id": "new"}]

    first = runner.run_batch(items, str(tmp_path), "")
    assert sorted(calls) == first_calls
    assert path.read_text(encoding="utf-8").splitlines()[0] == last_line

    calls.clear()
    again = runner.run_batch(items, str(tmp_path), "")
    assert calls == []
    assert sorted(again, key=lambda row: row["id"]) == sorted(first, key=lambda row: row["id"])


@pytest.mark.parametrize("saved", [None, b"", b'{"id": "saved"}\n', b'{"id": "saved"}\r\n'])
def test_open_results_for_append_adds_nothing_to_a_terminated_file(tmp_path, saved):
    path = tmp_path / "results.jsonl"
    if saved is not None:
        path.write_bytes(saved)

    with open_results_for_append(str(path), encoding="utf-8"):
        pass

    assert path.read_bytes() == (saved or b"")


def test_docvqa_resume_with_truncated_utf8_tail(tmp_path):
    saved = {"id": "done", "answer": "東京"}
    data = (json.dumps(saved, ensure_ascii=False) + '\n{"id":"retry","answer":"北').encode()[:-1]
    path = tmp_path / "results.jsonl"
    path.write_bytes(data)

    pending = {"id": "retry"}
    existing, remaining = docvqa.resume_batch([{"id": "done"}, pending], str(path), encoding="utf-8")

    assert existing == [saved]
    assert remaining == [pending]
    assert path.read_bytes() == data


def test_docvqa_retries_only_the_undecodable_row(tmp_path, monkeypatch):
    path = tmp_path / "results.jsonl"
    path.write_bytes(
        b'{"id":"a","hard":1}\n'
        b'{"id":"b","answer":"bad\xff","hard":0}\n'
        b'{"id":"c","hard":0}\n'
    )
    calls = []

    def answer(item, *args, **kwargs):
        calls.append(item["id"])
        return {"id": item["id"], "hard": 1}

    monkeypatch.setattr(docvqa, "process_one", answer)
    for _ in range(2):
        rows = docvqa.run_batch([{"id": key} for key in "abc"], str(tmp_path), "")
        assert sorted((row["id"], row["hard"]) for row in rows) == [("a", 1), ("b", 1), ("c", 0)]
    assert calls == ["b"]
