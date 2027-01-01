"""Dataset files saved with a UTF-8 byte-order mark must keep their item ids.

Excel's "CSV UTF-8" export writes a BOM, so the first header arrives as
"\\ufeffquestionId" or "\\ufeffuid". Reading such a file with plain utf-8 made
every id an empty string, and resume then treated all items as done.
"""

from __future__ import annotations

import csv
import json

from skillopt.envs.docvqa.dataloader import DocVQADataLoader
from skillopt.envs.officeqa.dataloader import OfficeQADataLoader

BOM = "\ufeff"


def _write_csv(path, header: list[str], rows: list[dict], bom: bool) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        if bom:
            f.write(BOM)
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def test_docvqa_csv_with_bom_keeps_question_ids(tmp_path):
    split = tmp_path / "val"
    split.mkdir()
    _write_csv(
        split / "val.csv",
        ["questionId", "question", "answer"],
        [
            {"questionId": "1", "question": "Total?", "answer": "2,000,000"},
            {"questionId": "2", "question": "City?", "answer": "Paris"},
        ],
        bom=True,
    )

    items = DocVQADataLoader().load_split_items(str(split))

    assert [item["id"] for item in items] == ["1", "2"]
    assert [item["questionId"] for item in items] == ["1", "2"]


def test_docvqa_csv_without_bom_is_unchanged(tmp_path):
    split = tmp_path / "val"
    split.mkdir()
    _write_csv(
        split / "val.csv",
        ["questionId", "question", "answer"],
        [
            {"questionId": "1", "question": "Total?", "answer": "2,000,000"},
            {"questionId": "2", "question": "City?", "answer": "Paris"},
        ],
        bom=False,
    )

    items = DocVQADataLoader().load_split_items(str(split))

    assert [item["id"] for item in items] == ["1", "2"]
    assert items[0]["question"] == "Total?"
    assert items[0]["answers"] == ["2,000,000"]
    assert items[1]["answers"] == ["Paris"]


def test_officeqa_csv_with_bom_keeps_uids(tmp_path):
    split = tmp_path / "val"
    split.mkdir()
    _write_csv(
        split / "val.csv",
        ["uid", "question", "ground_truth"],
        [
            {"uid": "1", "question": "Year?", "ground_truth": "1776"},
            {"uid": "2", "question": "Year?", "ground_truth": "1789"},
        ],
        bom=True,
    )

    items = OfficeQADataLoader().load_split_items(str(split))

    assert [item["id"] for item in items] == ["1", "2"]
    assert [item["uid"] for item in items] == ["1", "2"]


def test_officeqa_csv_without_bom_is_unchanged(tmp_path):
    split = tmp_path / "val"
    split.mkdir()
    _write_csv(
        split / "val.csv",
        ["uid", "question", "ground_truth"],
        [
            {"uid": "1", "question": "Year?", "ground_truth": "1776"},
            {"uid": "2", "question": "Year?", "ground_truth": "1789"},
        ],
        bom=False,
    )

    items = OfficeQADataLoader().load_split_items(str(split))

    assert [item["id"] for item in items] == ["1", "2"]
    assert [item["ground_truth"] for item in items] == ["1776", "1789"]


def test_officeqa_json_with_bom_loads(tmp_path):
    split = tmp_path / "val"
    split.mkdir()
    rows = [
        {"uid": "1", "question": "Year?", "ground_truth": "1776"},
        {"uid": "2", "question": "Year?", "ground_truth": "1789"},
    ]
    (split / "items.json").write_text(BOM + json.dumps(rows), encoding="utf-8")

    items = OfficeQADataLoader().load_split_items(str(split))

    assert [item["id"] for item in items] == ["1", "2"]


def test_officeqa_plain_json_is_unchanged(tmp_path):
    split = tmp_path / "val"
    split.mkdir()
    rows = [{"uid": "1", "question": "Year?", "ground_truth": "1776"}]
    (split / "items.json").write_text(json.dumps(rows), encoding="utf-8")

    items = OfficeQADataLoader().load_split_items(str(split))

    assert [item["id"] for item in items] == ["1"]
    assert items[0]["ground_truth"] == "1776"
