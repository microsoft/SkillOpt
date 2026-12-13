from __future__ import annotations

import json

from skillopt.envs.searchqa import rollout


def test_parse_microbatch_response_maps_ids():
    parsed = rollout._parse_microbatch_response(
        '```json\n{"a": "<answer>one</answer>", "b": "<answer>two</answer>"}\n```'
    )

    assert parsed == {
        "a": "<answer>one</answer>",
        "b": "<answer>two</answer>",
    }


def test_run_batch_groups_items_when_microbatch_enabled(tmp_path, monkeypatch):
    items = [
        {"id": str(index), "question": f"q{index}", "answers": [str(index)]}
        for index in range(4)
    ]
    calls = []

    def fake_process_microbatch(batch, *_args, **_kwargs):
        calls.append([item["id"] for item in batch])
        return [
            {
                "id": item["id"],
                "question": item["question"],
                "hard": 1,
                "soft": 1.0,
                "agent_ok": True,
            }
            for item in batch
        ]

    monkeypatch.setattr(rollout, "_process_microbatch", fake_process_microbatch)

    rows = rollout.run_batch(
        items,
        str(tmp_path),
        "skill",
        workers=1,
        rollout_microbatch_size=2,
    )

    assert [row["id"] for row in rows] == ["0", "1", "2", "3"]
    assert calls == [["0", "1"], ["2", "3"]]
    lines = (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["id"] for line in lines] == ["0", "1", "2", "3"]


def test_microbatch_falls_back_to_individual_items_on_bad_json(tmp_path, monkeypatch):
    items = [
        {"id": "a", "question": "qa", "context": "ca", "answers": ["a"]},
        {"id": "b", "question": "qb", "context": "cb", "answers": ["b"]},
    ]
    monkeypatch.setattr(rollout, "is_target_exec_backend", lambda: False)
    monkeypatch.setattr(rollout, "chat_target", lambda **_kwargs: ("not-json", {}))
    calls = []

    def fake_process_one(item, *_args, **_kwargs):
        calls.append(item["id"])
        return {"id": item["id"], "agent_ok": True, "hard": 1, "soft": 1.0}

    monkeypatch.setattr(rollout, "process_one", fake_process_one)

    rows = rollout._process_microbatch(
        items,
        str(tmp_path),
        "skill",
        1,
        False,
        "",
        None,
        10,
        1024,
    )

    assert calls == ["a", "b"]
    assert [row["id"] for row in rows] == ["a", "b"]


def test_microbatch_preserves_evaluation_detail_for_reflection(tmp_path, monkeypatch):
    items = [
        {"id": "a", "question": "qa", "context": "ca", "answers": ["a"]},
        {"id": "b", "question": "qb", "context": "cb", "answers": ["b"]},
    ]
    monkeypatch.setattr(rollout, "is_target_exec_backend", lambda: False)
    monkeypatch.setattr(
        rollout,
        "chat_target",
        lambda **_kwargs: (
            '{"a":"<answer>a</answer>","b":"<answer>wrong</answer>"}',
            {},
        ),
    )

    rows = rollout._process_microbatch(
        items,
        str(tmp_path),
        "skill",
        1,
        False,
        "",
        None,
        10,
        1024,
    )

    assert [row["hard"] for row in rows] == [1, 0]
    conversation = json.loads(
        (tmp_path / "predictions" / "a" / "conversation.json").read_text(
            encoding="utf-8"
        )
    )
    assert conversation[-1]["role"] == "system"
    assert "[EVALUATION RESULT]" in conversation[-1]["content"]
