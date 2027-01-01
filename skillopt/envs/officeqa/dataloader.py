from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from skillopt.datasets.base import SplitDataLoader


def _parse_list_field(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    if not text:
        return []
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        loaded = None
    if isinstance(loaded, list):
        return [str(item).strip() for item in loaded if str(item).strip()]
    if "\n" in text:
        return [part.strip() for part in text.splitlines() if part.strip()]
    if "," in text and not text.lower().endswith(".txt"):
        return [part.strip() for part in text.split(",") if part.strip()]
    return [text]


def _first_text(row: dict, *keys: str) -> str:
    """Return the first field that is present and non-blank, as stripped text.

    Unlike ``row.get(a) or row.get(b)``, a numeric ``0`` from JSON counts as
    present instead of being skipped as falsy. An integral float such as
    ``1776.0`` (a JSON float column) is written as ``"1776"`` so it matches an
    integer answer.
    """
    for key in keys:
        value = row.get(key)
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _normalize_row(row: dict[str, str]) -> dict:
    item_id = _first_text(row, "uid", "id")
    question = str(row.get("question") or "").strip()
    ground_truth = _first_text(row, "ground_truth", "answer")
    task_type = str(row.get("category") or row.get("difficulty") or "officeqa").strip() or "officeqa"
    source_files = _parse_list_field(row.get("source_files"))
    source_docs = _parse_list_field(row.get("source_docs"))
    split = str(row.get("split") or "").strip()
    return {
        "id": item_id,
        "uid": item_id,
        "question": question,
        "ground_truth": ground_truth,
        "answers": [ground_truth] if ground_truth else [],
        "task_type": task_type,
        "category": task_type,
        "source_files": source_files,
        "source_docs": source_docs,
        "split": split,
    }


class OfficeQADataLoader(SplitDataLoader):
    def load_split_items(self, split_path: str) -> list[dict]:
        path = Path(split_path)
        csv_files = sorted(path.glob("*.csv"))
        if csv_files:
            with csv_files[0].open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                return [_normalize_row(row) for row in reader]

        json_files = sorted(path.glob("*.json"))
        if json_files:
            with json_files[0].open(encoding="utf-8-sig") as f:
                data = json.load(f)
            if not isinstance(data, list):
                raise ValueError(f"Expected JSON array in {json_files[0]}")
            return [_normalize_row(item) for item in data]

        raise FileNotFoundError(f"No .csv or .json file found in {split_path}")
