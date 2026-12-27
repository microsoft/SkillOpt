"""A file holding one record must load as one item, not as its field values."""

import json

from skillopt.datasets.base import _load_json_or_jsonl

RECORD = {"id": "t1", "question": "What is 2+2?", "answer": "4"}


def test_single_line_jsonl_record_is_one_item(tmp_path):
    path = tmp_path / "one.jsonl"
    path.write_text(json.dumps(RECORD) + "\n", encoding="utf-8")

    assert _load_json_or_jsonl(str(path)) == [RECORD]


def test_single_json_object_is_one_item(tmp_path):
    path = tmp_path / "one.json"
    path.write_text(json.dumps(RECORD), encoding="utf-8")

    assert _load_json_or_jsonl(str(path)) == [RECORD]


def test_multi_line_jsonl_is_unchanged(tmp_path):
    other = {"id": "t2", "question": "What is 3+3?", "answer": "6"}
    path = tmp_path / "two.jsonl"
    path.write_text(json.dumps(RECORD) + "\n" + json.dumps(other) + "\n", encoding="utf-8")

    assert _load_json_or_jsonl(str(path)) == [RECORD, other]


def test_mapping_of_records_still_yields_its_records(tmp_path):
    other = {"id": "t2", "question": "What is 3+3?", "answer": "6"}
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"t1": RECORD, "t2": other}), encoding="utf-8")

    assert _load_json_or_jsonl(str(path)) == [RECORD, other]


def test_data_wrapper_still_yields_its_list(tmp_path):
    path = tmp_path / "wrapped.json"
    path.write_text(json.dumps({"data": [RECORD]}), encoding="utf-8")

    assert _load_json_or_jsonl(str(path)) == [RECORD]


def test_searchqa_raw_loader_keeps_a_single_jsonl_record(tmp_path):
    from skillopt.envs.searchqa.dataloader import _load_items

    path = tmp_path / "one.jsonl"
    path.write_text(json.dumps(RECORD) + "\n", encoding="utf-8")
    assert _load_items(str(path)) == [RECORD]


def test_spreadsheetbench_keeps_a_single_json_task_and_empty_wrapper(tmp_path):
    from skillopt.envs.spreadsheetbench.rollout import load_items

    path = tmp_path / "tasks.json"
    task = {"id": "t1", "instruction": "Sum column A"}
    path.write_text(json.dumps(task), encoding="utf-8")
    assert load_items(str(path)) == [task]
    path.write_text(json.dumps({"data": []}), encoding="utf-8")
    assert load_items(str(path)) == []
