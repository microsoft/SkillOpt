"""DocVQA gold answers are read from the CSV as written.

The answer column holds either a list literal such as ``['1,234', '1234']``
or a single plain answer. A plain answer must not be evaluated as a Python
literal: ``1,234`` is a tuple to ``ast.literal_eval`` and ``0.50`` is a float.
"""

from __future__ import annotations

import csv
import json

import pytest

from skillopt.envs.docvqa.dataloader import DocVQADataLoader, _parse_answers


@pytest.mark.parametrize(
    "raw",
    ["1,234", "2,000,000", "1,234.56", "0.50", "3.10", "1e3", "12", "-5", "Paris", "(555) 123-4567", "None"],
)
def test_plain_answer_is_kept_as_written(raw):
    assert _parse_answers(raw) == [raw]


def test_plain_answer_is_stripped():
    assert _parse_answers("  2,000,000 \n") == ["2,000,000"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("['1,234', '1234']", ["1,234", "1234"]),
        ('["0.50", " $3.10 "]', ["0.50", "$3.10"]),
        ("['Paris', '', '  ']", ["Paris"]),
        ("[]", []),
    ],
)
def test_list_literal_is_parsed_into_its_answers(raw, expected):
    assert _parse_answers(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", None])
def test_missing_answer_gives_no_answers(raw):
    assert _parse_answers(raw) == []


@pytest.mark.parametrize(("raw", "expected"), [("'Paris'", ["Paris"]), ('"1,234"', ["1,234"]), ("'90s", ["'90s"])])
def test_quoted_answer_is_unquoted(raw, expected):
    assert _parse_answers(raw) == expected


def test_malformed_list_literal_is_kept_as_text():
    assert _parse_answers("[1,234") == ["[1,234"]


def test_loader_reads_a_comma_number_answer_from_csv(tmp_path):
    split = tmp_path / "val"
    split.mkdir()
    with (split / "val.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["questionId", "question", "answer", "image_path"])
        writer.writeheader()
        writer.writerow(
            {"questionId": "1", "question": "What is the total?", "answer": "2,000,000", "image_path": "a.png"}
        )
        writer.writerow(
            {"questionId": "2", "question": "Which city?", "answer": "['Paris', 'paris']", "image_path": "b.png"}
        )

    items = DocVQADataLoader().load_split_items(str(split))

    assert items[0]["answers"] == ["2,000,000"]
    assert items[0]["answer"] == "2,000,000"
    assert items[1]["answers"] == ["Paris", "paris"]


@pytest.mark.parametrize("suffix", ["json", "jsonl", "csv"])
def test_ratio_split_reloads_docvqa_answers(tmp_path, suffix):
    source = tmp_path / f"questions.{suffix}"
    rows = [{"id": str(i), "question": f"Q{i}?", "image_path": f"{i}.png", "answer": "1,234"} for i in range(10)]
    if suffix == "csv":
        with source.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    else:
        rows[0]["answers"] = ["1,234", "1234"]
        rows[1]["answer"] = 0
        rows[2]["answer"] = ""
        rows[2]["ground_truth"] = "Paris"
        rows[3] = {"id": "3", "question": "Total? document_path: invoice.png", "answer": "0.50"}
        text = json.dumps(rows) if suffix == "json" else "\n".join(map(json.dumps, rows))
        source.write_text(text, encoding="utf-8")

    loader = DocVQADataLoader(data_path=str(source), split_mode="ratio", split_ratio="2:1:7")
    loader.setup({"out_root": str(tmp_path), "env": "docvqa"})

    assert [len(loader.train_items), len(loader.val_items), len(loader.test_items)] == [2, 1, 7]
    items = {item["id"]: item for item in loader.train_items + loader.val_items + loader.test_items}
    assert items["0"]["image_paths"] == ["0.png"]
    assert items["0"]["answer"] == "1,234"
    if suffix == "csv":
        assert items["0"]["answers"] == ["1,234"]
    else:
        assert items["0"]["answers"] == ["1,234", "1234"]
        assert items["1"]["answers"] == ["0"]
        assert items["2"]["answers"] == ["Paris"]
        assert items["3"]["image_paths"] == ["invoice.png"]


def test_split_dir_keeps_csv_precedence_and_can_reload_generated_items(tmp_path):
    loader = DocVQADataLoader(split_mode="split_dir")
    with pytest.raises(FileNotFoundError, match="json"):
        loader.load_split_items(str(tmp_path))

    (tmp_path / "val.json").write_text('[{"answers": [0, "zero"]}]', encoding="utf-8")
    assert loader.load_split_items(str(tmp_path))[0]["answers"] == ["0", "zero"]
    (tmp_path / "val.csv").write_text("answer\nParis\n", encoding="utf-8")
    assert loader.load_split_items(str(tmp_path))[0]["answer"] == "Paris"
    (tmp_path / "items.json").write_text('[{"answer": "generated"}]', encoding="utf-8")
    assert DocVQADataLoader(split_mode="ratio").load_split_items(str(tmp_path))[0]["answer"] == "generated"
